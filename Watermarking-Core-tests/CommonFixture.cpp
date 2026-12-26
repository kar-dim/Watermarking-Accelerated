#include "../Watermarking-Core/AuxiliaryMux.hpp"
#include "../Watermarking-Core/AvUtil.hpp"
#include "../Watermarking-Core/CheckedSize.hpp"
#include "../Watermarking-Core/Deinterlace.hpp"
#include "../Watermarking-Core/EncodeOptions.hpp"
#include "../Watermarking-Core/half_float.hpp"
#include "../Watermarking-Core/ImageDecoders.hpp"
#include "../Watermarking-Core/ImagePixels.hpp"
#include "../Watermarking-Core/utils.hpp"
#include "../Watermarking-Core/video_utils.hpp"
#include "../Watermarking-Core/VideoProcessingContext.hpp"
#include "../Watermarking-Core/WatermarkCrypto.hpp"
#if defined(_USE_OPENCL_) || defined(_USE_CUDA_)
#include "../Watermarking-Core/HdrTonemapCurves.hpp"
#endif
#if defined(_USE_OPENCL_)
#include "../Watermarking-Core/kernels/half_kernels.hpp"
#include "../Watermarking-Core/OclArray.hpp"
#include "../Watermarking-Core/OclVideoDevice.hpp"
#include "../Watermarking-Core/opencl_utils.hpp"
#pragma push_macro("small")
#include <d3d11.h>
extern "C" {
#include "libavutil/hwcontext_d3d11va.h"
}
#pragma pop_macro("small")
#include <cstdlib>
#include <optional>
#elif defined(_USE_CUDA_)
#include "../Watermarking-Core/cuda_utils.hpp"
#include "../Watermarking-Core/CudaArray.hpp"
#include "../Watermarking-Core/CudaStreamManager.hpp"
#include "../Watermarking-Core/nvjpeg_utils.hpp"
#endif
#include "OutputFile.hpp"
#include "WatermarkCore.hpp"
#include "VideoBatch.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <future>
#include <gtest/gtest.h>
#include <iomanip>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <map>
#include <omp.h>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
// needs <cstdio> first (FILE)
#include <jpeglib.h>
#include <png.h>
#include <webp/encode.h>
#include <zlib.h>

#if defined(_USE_EIGEN_)
#include "../Watermarking-Core/utils.hpp"
#include "../Watermarking-Core/WatermarkEigen.hpp"
#endif

extern "C" {
#include "libavfilter/buffersink.h"
#include "libavutil/common.h"
#include "libavutil/dict.h"
#include "libavutil/hwcontext.h"
#include "libavutil/log.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
}

/*!
 *  \brief  Comprehensive unit, integration, and regression tests for Watermarking-Core
 *  \author Dimitris Karatzas
 */

using namespace WatermarkCore;
namespace fs = std::filesystem;

namespace {
constexpr int defaultP = 3;
constexpr float defaultPsnr = 40.0f;
constexpr const char* defaultPassword = "random_watermark_password";
const fs::path colorImage = "samples/images/512.png";
const fs::path grayImage = "samples/images/512_gray.jpg";
const fs::path alphaImage = "samples/images/4k_argb.png";
// one RGB value everywhere, the prediction system is singular
const fs::path flatImage = "samples/images/1080p_flat.png";
// 720p.png stored rotated 90 degrees counter-clockwise with EXIF orientation 6
const fs::path exifImage = "samples/images/720p_exif6.jpg";

// render digests in the form used by the published SHA-256 test vectors
std::string hexDigest(const std::array<uint8_t, 32>& digest) {
    std::ostringstream result;
    result << std::hex << std::setfill('0');
    for (const uint8_t byte : digest)
        result << std::setw(2) << static_cast<unsigned int>(byte);
    return result.str();
}

// every 24-bit random value once as x1 and once as x2
std::vector<uint32_t> everyRandomPair() {
    constexpr uint32_t count = 1u << 24;
    std::vector<uint32_t> pairs(2 * static_cast<size_t>(count));
    for (uint32_t i = 0; i < count; ++i) {
        pairs[2 * static_cast<size_t>(i)] = i;
        pairs[(2 * static_cast<size_t>(i)) + 1] = ((i * 0x9E3779B1u) + 0x2545F4u) & 0xFFFFFFu;
    }
    return pairs;
}

// the reference transform of the CPU on every pair
std::vector<float> referenceBoxMuller(const std::vector<uint32_t>& randomPairs) {
    std::vector<float> normals(randomPairs.size());
    for (size_t i = 0; i < randomPairs.size(); i += 2)
        std::tie(normals[i], normals[i + 1]) = WatermarkCrypto::generateBoxMullerNormalPair(static_cast<uint64_t>(randomPairs[i]) << 40, static_cast<uint64_t>(randomPairs[i + 1]) << 40);
    return normals;
}

// the scalar reference watermark: ChaCha20 block by block, the reference transform, half rounding
std::vector<uint16_t> referenceWatermark(const std::array<uint32_t, 16>& baseState, const int64_t numElements) {
    std::vector<uint16_t> halfBits(static_cast<size_t>(numElements));
    for (int64_t block = 0; block * 8 < numElements; ++block) {
        const std::array<uint64_t, 8> randomBits = WatermarkCrypto::chacha20Block(baseState, static_cast<uint64_t>(block));
        for (int j = 0; j < 8 && (block * 8) + j < numElements; ++j) {
            const auto [z0, z1] = WatermarkCrypto::generateBoxMullerNormalPair(randomBits[j & ~1], randomBits[j | 1]);
            halfBits[static_cast<size_t>((block * 8) + j)] = HalfFloat::fromFloat((j & 1) ? z1 : z0);
        }
    }
    return halfBits;
}

// empty when "actual" and "expected" have the same bits
template <typename T>
std::string bitDifferences(const std::vector<T>& actual, const std::vector<T>& expected) {
    using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint16_t>;
    if (actual.size() != expected.size())
        return std::format("size {} instead of {}", actual.size(), expected.size());
    size_t differences = 0;
    std::string first;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (std::bit_cast<Bits>(actual[i]) == std::bit_cast<Bits>(expected[i]))
            continue;
        if (differences++ == 0)
            first = std::format("first at {}: {:#x} instead of {:#x}", i, std::bit_cast<Bits>(actual[i]), std::bit_cast<Bits>(expected[i]));
    }
    return differences == 0 ? std::string() : std::format("{} of {} values differ, {}", differences, actual.size(), first);
}

#if defined(_USE_CUDA_) || defined(_USE_OPENCL_)
// the Box-Muller transform and the watermark of the device generation kernels (the selected GPU)
#if defined(_USE_CUDA_)
std::vector<float> deviceBoxMuller(const std::vector<uint32_t>& randomPairs) {
    const cudaStream_t stream = CudaStreamManager::getInstance().getComputeStream();
    const int count = static_cast<int>(randomPairs.size());
    const CudaArray<uint32_t> input(count, 1, randomPairs.data(), stream);
    CudaArray<float> normals(count, stream);
    cuda_utils::launchBoxMullerKernel(input.data(), normals.data(), count / 2, stream);
    std::vector<float> result(randomPairs.size());
    normals.toHost(result.data());
    return result;
}

std::vector<uint16_t> deviceWatermark(const std::array<uint32_t, 16>& baseState, const int64_t numElements) {
    const cudaStream_t stream = CudaStreamManager::getInstance().getComputeStream();
    CudaArray<__half> watermark(static_cast<int>(numElements), stream);
    cuda_utils::launchGenerateWatermarkKernel(baseState, watermark.data(), numElements, stream);
    std::vector<uint16_t> halfBits(static_cast<size_t>(numElements));
    watermark.toHost(reinterpret_cast<__half*>(halfBits.data()));
    return halfBits;
}
#else
std::vector<float> deviceBoxMuller(const std::vector<uint32_t>& randomPairs) {
    auto& queueManager = OclQueueManager::getInstance();
    const int count = static_cast<int>(randomPairs.size());
    const OclArray<uint32_t> input(count, 1, randomPairs.data(), queueManager.getQueueRaw());
    const OclArray<float> normals(count, queueManager.getQueueRaw());
    cl_utils::launchBoxMullerKernel(input.clBuffer(), normals.clBuffer(), count / 2, queueManager.getQueue());
    std::vector<float> result(randomPairs.size());
    normals.toHost(result.data());
    return result;
}

std::vector<uint16_t> deviceWatermark(const std::array<uint32_t, 16>& baseState, const int64_t numElements) {
    auto& queueManager = OclQueueManager::getInstance();
    const OclArray<cl_half> watermark(static_cast<int>(numElements), queueManager.getQueueRaw());
    cl_utils::launchGenerateWatermarkKernel(baseState, watermark.clBuffer(), numElements, queueManager.getQueue());
    std::vector<uint16_t> halfBits(static_cast<size_t>(numElements));
    watermark.toHost(halfBits.data());
    return halfBits;
}
#endif

// runs "check" (with the device name) on the GPUs: CUDA the first device, OpenCL every device
template <typename Check>
void forEachDevice(Check&& check) {
#if defined(_USE_CUDA_)
    ASSERT_TRUE(initializeEnvironment(0));
    check(getDeviceName());
#else
    const std::vector<std::string> devices = getAvailableDevices();
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex))) << devices[deviceIndex];
        check(devices[deviceIndex]);
    }
    ASSERT_TRUE(initializeEnvironment(0));
#endif
}
#endif

// forEachDevice for tests that also run on Eigen
template <typename Check>
void forEachBackendDevice(Check&& check) {
#if defined(_USE_GPU_)
    forEachDevice(check);
#else
    check(std::string("CPU"));
#endif
}

// true when the selected device can process decoder surfaces
bool sharesVideoSurfaces() {
#if defined(_USE_OPENCL_)
    return OclQueueManager::getInstance().getVideoInterop() != nullptr;
#elif defined(_USE_CUDA_)
    return true;
#else
    return false;
#endif
}

// wait for backend work before copying the embedded pixels to the host
SessionPixelData embedAndRead(ImageSession* session) {
    embedImage(session);
    finish();
    return getSessionPixelData(session);
}

// writes a 24-bit BMP filled with deterministic noise
void writeNoiseBmp(const fs::path& path, const int width, const int height) {
    const int rowBytes = ((width * 3) + 3) & ~3;
    const uint32_t pixelBytes = static_cast<uint32_t>(rowBytes) * height;
    std::vector<uint8_t> bmp(54 + pixelBytes);
    const auto put32 = [&bmp](const size_t offset, const uint32_t value) {
        for (int i = 0; i < 4; ++i)
            bmp[offset + i] = static_cast<uint8_t>(value >> (8 * i));
    };
    bmp[0] = 'B';
    bmp[1] = 'M';
    put32(2, static_cast<uint32_t>(bmp.size()));
    put32(10, 54);
    put32(14, 40);
    put32(18, static_cast<uint32_t>(width));
    put32(22, static_cast<uint32_t>(height));
    bmp[26] = 1;
    bmp[28] = 24;
    put32(34, pixelBytes);
    uint32_t state = 12345;
    for (size_t i = 54; i < bmp.size(); ++i) {
        state = (state * 1664525u) + 1013904223u;
        bmp[i] = static_cast<uint8_t>(state >> 24);
    }
    std::ofstream output(path, std::ios::binary);
    ASSERT_TRUE(output.write(reinterpret_cast<const char*>(bmp.data()), static_cast<std::streamsize>(bmp.size())));
}

// writes an 8-bit binary PGM (one channel) filled with deterministic noise
void writeNoisePgm(const fs::path& path, const int width, const int height) {
    std::string pgm = std::format("P5\n{} {}\n255\n", width, height);
    uint32_t state = 54321;
    for (int i = 0; i < width * height; ++i) {
        state = (state * 1664525u) + 1013904223u;
        pgm.push_back(static_cast<char>(state >> 24));
    }
    std::ofstream output(path, std::ios::binary);
    ASSERT_TRUE(output.write(pgm.data(), static_cast<std::streamsize>(pgm.size())));
}

// the stored pixel (as in the file) of the displayed pixel (x, y) for an EXIF orientation 1-8 (the same table as PIL's ImageOps.exif_transpose)
std::pair<int, int> orientedSource(const int x, const int y, const int storedWidth, const int storedHeight, const int orientation) {
    switch (orientation) {
    case 2: return {storedWidth - 1 - x, y};
    case 3: return {storedWidth - 1 - x, storedHeight - 1 - y};
    case 4: return {x, storedHeight - 1 - y};
    case 5: return {y, x};
    case 6: return {y, storedHeight - 1 - x};
    case 7: return {storedWidth - 1 - y, storedHeight - 1 - x};
    case 8: return {storedWidth - 1 - y, x};
    default: return {x, y};
    }
}

// writes displayed pixels as quality 100 4:4:4 JPEG with EXIF orientation tag
void writeOrientedJpeg(const fs::path& path, const std::vector<uint8_t>& displayed, const int width, const int height, const int channels, const int orientation) {
    const bool swapAxes = orientation >= 5;
    const int storedWidth = swapAxes ? height : width;
    const int storedHeight = swapAxes ? width : height;
    std::vector<uint8_t> stored(displayed.size());
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            const auto [storedX, storedY] = orientedSource(x, y, storedWidth, storedHeight, orientation);
            for (int channel = 0; channel < channels; ++channel)
                stored[(static_cast<size_t>(storedY) * storedWidth + storedX) * channels + channel] = displayed[(static_cast<size_t>(y) * width + x) * channels + channel];
        }
    // APP1: "Exif\0\0", little endian TIFF header, IFD0 with one entry (0x0112 orientation, SHORT)
    const uint8_t exif[] = {'E', 'x', 'i', 'f', 0, 0, 'I', 'I', 0x2A, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, static_cast<uint8_t>(orientation), 0, 0, 0, 0, 0, 0, 0};
    std::vector<uint8_t> jpeg(stored.size() * 2 + 65536);
    unsigned char* buffer = jpeg.data();
    unsigned long size = static_cast<unsigned long>(jpeg.size());
    jpeg_compress_struct compressor{};
    jpeg_error_mgr errors{};
    compressor.err = jpeg_std_error(&errors);
    jpeg_create_compress(&compressor);
    jpeg_mem_dest(&compressor, &buffer, &size);
    compressor.image_width = static_cast<JDIMENSION>(storedWidth);
    compressor.image_height = static_cast<JDIMENSION>(storedHeight);
    compressor.input_components = channels;
    compressor.in_color_space = channels == 3 ? JCS_RGB : JCS_GRAYSCALE;
    jpeg_set_defaults(&compressor);
    jpeg_set_quality(&compressor, 100, TRUE);
    // no chroma subsampling: block of one color decodes to the same pixels wherever it is (only its DC coefficient, no upsampling)
    for (int component = 0; component < compressor.num_components; ++component)
        compressor.comp_info[component].h_samp_factor = compressor.comp_info[component].v_samp_factor = 1;
    compressor.write_JFIF_header = FALSE;
    jpeg_start_compress(&compressor, TRUE);
    jpeg_write_marker(&compressor, JPEG_APP0 + 1, exif, sizeof(exif));
    for (int row = 0; row < storedHeight; ++row) {
        JSAMPROW rowPointer = stored.data() + static_cast<size_t>(row) * storedWidth * channels;
        jpeg_write_scanlines(&compressor, &rowPointer, 1);
    }
    jpeg_finish_compress(&compressor);
    jpeg_destroy_compress(&compressor);
    // the buffer was large enough, libjpeg did not replace it
    ASSERT_EQ(buffer, jpeg.data());
    std::ofstream output(path, std::ios::binary);
    ASSERT_TRUE(output.write(reinterpret_cast<const char*>(jpeg.data()), static_cast<std::streamsize>(size)));
}

// read the whole file for codec comparisons and destination-preservation checks
std::vector<uint8_t> readBytes(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

// gradients plus deterministic noise, row-major interleaved
std::vector<uint8_t> jpegTestPattern(const int width, const int height, const int components) {
    std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * components);
    uint32_t state = 4242;
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            for (int component = 0; component < components; ++component) {
                state = (state * 1664525u) + 1013904223u;
                pixels[(static_cast<size_t>(y) * width + x) * components + component] = static_cast<uint8_t>((x * 3) + (y * 2) + (component * 60) + (state >> 27));
            }
    return pixels;
}

// writes pixels (row-major interleaved, 1, 3 or 4 components) as quality 90 JPEG
void writeJpeg(const fs::path& path, const std::vector<uint8_t>& pixels, const int width, const int height, const int components, const int sampling, const bool progressive) {
    std::vector<uint8_t> jpeg(pixels.size() * 2 + 65536);
    unsigned char* buffer = jpeg.data();
    unsigned long size = static_cast<unsigned long>(jpeg.size());
    jpeg_compress_struct compressor{};
    jpeg_error_mgr errors{};
    compressor.err = jpeg_std_error(&errors);
    jpeg_create_compress(&compressor);
    jpeg_mem_dest(&compressor, &buffer, &size);
    compressor.image_width = static_cast<JDIMENSION>(width);
    compressor.image_height = static_cast<JDIMENSION>(height);
    compressor.input_components = components;
    compressor.in_color_space = components == 4 ? JCS_CMYK : components == 3 ? JCS_RGB : JCS_GRAYSCALE;
    jpeg_set_defaults(&compressor);
    jpeg_set_quality(&compressor, 90, TRUE);
    compressor.comp_info[0].h_samp_factor = compressor.comp_info[0].v_samp_factor = sampling;
    for (int component = 1; component < compressor.num_components; ++component)
        compressor.comp_info[component].h_samp_factor = compressor.comp_info[component].v_samp_factor = 1;
    if (progressive)
        jpeg_simple_progression(&compressor);
    jpeg_start_compress(&compressor, TRUE);
    for (int row = 0; row < height; ++row) {
        JSAMPROW rowPointer = const_cast<uint8_t*>(pixels.data()) + static_cast<size_t>(row) * width * components;
        jpeg_write_scanlines(&compressor, &rowPointer, 1);
    }
    jpeg_finish_compress(&compressor);
    jpeg_destroy_compress(&compressor);
    // the buffer was large enough, libjpeg did not replace it
    ASSERT_EQ(buffer, jpeg.data());
    std::ofstream output(path, std::ios::binary);
    ASSERT_TRUE(output.write(reinterpret_cast<const char*>(jpeg.data()), static_cast<std::streamsize>(size)));
}

struct DecodedJpeg {
    std::vector<uint8_t> pixels; // row-major interleaved
    int width = 0;
    int height = 0;
    int components = 0;
    // sampling factor of the first component (2 for 4:2:0)
    int lumaSampling = 0;
};

// libjpeg's decode with its defaults (as CImg decodes)
DecodedJpeg decodeJpeg(const fs::path& path) {
    const std::vector<uint8_t> file = readBytes(path);
    jpeg_decompress_struct decompressor{};
    jpeg_error_mgr errors{};
    decompressor.err = jpeg_std_error(&errors);
    jpeg_create_decompress(&decompressor);
    jpeg_mem_src(&decompressor, file.data(), static_cast<unsigned long>(file.size()));
    jpeg_read_header(&decompressor, TRUE);
    DecodedJpeg decoded;
    decoded.lumaSampling = decompressor.comp_info[0].h_samp_factor;
    jpeg_start_decompress(&decompressor);
    decoded.width = static_cast<int>(decompressor.output_width);
    decoded.height = static_cast<int>(decompressor.output_height);
    decoded.components = decompressor.output_components;
    decoded.pixels.resize(static_cast<size_t>(decoded.width) * decoded.height * decoded.components);
    while (decompressor.output_scanline < decompressor.output_height) {
        JSAMPROW rowPointer = decoded.pixels.data() + static_cast<size_t>(decompressor.output_scanline) * decoded.width * decoded.components;
        jpeg_read_scanlines(&decompressor, &rowPointer, 1);
    }
    jpeg_finish_decompress(&decompressor);
    jpeg_destroy_decompress(&decompressor);
    return decoded;
}

#if defined(_USE_CUDA_)
// true when nvJPEG decodes the file (no CImg fallback)
bool decodesWithNvJpeg(const fs::path& path) {
    const std::vector<uint8_t> file = readBytes(path);
    return nvjpeg_utils::decode(file.data(), file.size(), CudaStreamManager::getInstance().getComputeStream()).has_value();
}
#endif

void writeBytes(const fs::path& path, const std::vector<uint8_t>& bytes) {
    std::ofstream output(path, std::ios::binary);
    ASSERT_TRUE(output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())));
}

void append(std::vector<uint8_t>& bytes, const std::vector<uint8_t>& more) { bytes.insert(bytes.end(), more.begin(), more.end()); }

// little endian integers of the image file headers
void append16(std::vector<uint8_t>& bytes, const uint32_t value) { append(bytes, {static_cast<uint8_t>(value), static_cast<uint8_t>(value >> 8)}); }
void append32(std::vector<uint8_t>& bytes, const uint32_t value) {
    append16(bytes, value);
    append16(bytes, value >> 16);
}

// the pixels as a file with this EXIF orientation stores them
std::vector<uint8_t> storedPixels(const std::vector<uint8_t>& displayed, const int width, const int height, const int channels, const int orientation) {
    const int storedWidth = orientation >= 5 ? height : width;
    const int storedHeight = orientation >= 5 ? width : height;
    std::vector<uint8_t> stored(displayed.size());
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            const auto [storedX, storedY] = orientedSource(x, y, storedWidth, storedHeight, orientation);
            for (int channel = 0; channel < channels; ++channel)
                stored[(static_cast<size_t>(storedY) * storedWidth + storedX) * channels + channel] = displayed[(static_cast<size_t>(y) * width + x) * channels + channel];
        }
    return stored;
}

// TIFF header and IFD0 with only the orientation tag
std::vector<uint8_t> exifOrientationBlock(const int orientation) { return {'I', 'I', 0x2A, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, static_cast<uint8_t>(orientation), 0, 0, 0, 0, 0, 0, 0}; }

struct TiffFixture {
    int width = 0;
    int height = 0;
    int channels = 3;
    int photometric = 2;
    int compression = 1;
    int predictor = 1;
    int orientation = 1;
    int rowsPerStrip = 16;
};

// 8-bit TIFF with interleaved strips, the bundled libtiff cannot write Deflate
std::vector<uint8_t> tiffFile(const TiffFixture& tiff, const std::vector<uint8_t>& pixels) {
    const size_t rowBytes = static_cast<size_t>(tiff.width) * tiff.channels;
    std::vector<uint8_t> file{'I', 'I', 0x2A, 0, 0, 0, 0, 0};
    std::vector<uint32_t> offsets, sizes;
    for (int top = 0; top < tiff.height; top += tiff.rowsPerStrip) {
        const int rows = std::min(tiff.rowsPerStrip, tiff.height - top);
        std::vector<uint8_t> strip(pixels.begin() + static_cast<ptrdiff_t>(top * rowBytes), pixels.begin() + static_cast<ptrdiff_t>((top + rows) * rowBytes));
        if (tiff.predictor == 2)
            for (int row = 0; row < rows; ++row)
                for (size_t i = rowBytes - 1; i >= static_cast<size_t>(tiff.channels); --i)
                    strip[row * rowBytes + i] -= strip[row * rowBytes + i - tiff.channels];
        if (tiff.compression != 1) {
            uLongf size = compressBound(static_cast<uLong>(strip.size()));
            std::vector<uint8_t> packed(size);
            EXPECT_EQ(compress(packed.data(), &size, strip.data(), static_cast<uLong>(strip.size())), Z_OK);
            packed.resize(size);
            strip = std::move(packed);
        }
        offsets.push_back(static_cast<uint32_t>(file.size()));
        sizes.push_back(static_cast<uint32_t>(strip.size()));
        append(file, strip);
    }
    if (file.size() % 2 != 0)
        file.push_back(0);
    // arrays longer than one value live outside the directory
    const auto arrayOffset = [&file](const std::vector<uint32_t>& values) {
        if (values.size() == 1)
            return values.front();
        const auto offset = static_cast<uint32_t>(file.size());
        for (const uint32_t value : values)
            append32(file, value);
        return offset;
    };
    const uint32_t offsetsAt = arrayOffset(offsets), sizesAt = arrayOffset(sizes);
    const auto bitsAt = static_cast<uint32_t>(file.size());
    for (int channel = 0; channel < tiff.channels; ++channel)
        append16(file, 8);
    if (file.size() % 2 != 0)
        file.push_back(0);
    const auto directory = static_cast<uint32_t>(file.size());
    const auto strips = static_cast<uint32_t>(offsets.size());
    constexpr uint32_t shortType = 3, longType = 4;
    const std::vector<std::array<uint32_t, 4>> entries{
        {256, longType,  1,                                    static_cast<uint32_t>(tiff.width)       },
        {257, longType,  1,                                    static_cast<uint32_t>(tiff.height)      },
        {258, shortType, static_cast<uint32_t>(tiff.channels),
         tiff.channels > 2    ? bitsAt
            : tiff.channels == 2 ? 0x80008u
                                 : 8u                                                                  },
        {259, shortType, 1,                                    static_cast<uint32_t>(tiff.compression) },
        {262, shortType, 1,                                    static_cast<uint32_t>(tiff.photometric) },
        {273, longType,  strips,                               offsetsAt                               },
        {274, shortType, 1,                                    static_cast<uint32_t>(tiff.orientation) },
        {277, shortType, 1,                                    static_cast<uint32_t>(tiff.channels)    },
        {278, longType,  1,                                    static_cast<uint32_t>(tiff.rowsPerStrip)},
        {279, longType,  strips,                               sizesAt                                 },
        {317, shortType, 1,                                    static_cast<uint32_t>(tiff.predictor)   },
    };
    append16(file, static_cast<uint32_t>(entries.size()));
    for (const auto& [tag, type, count, value] : entries) {
        append16(file, tag);
        append16(file, type);
        append32(file, count);
        append32(file, value);
    }
    append32(file, 0);
    for (int byte = 0; byte < 4; ++byte)
        file[4 + byte] = static_cast<uint8_t>(directory >> (8 * byte));
    return file;
}

// uncompressed BMP, "extra" holds the palette or the bit masks and "rows" the padded pixel rows
std::vector<uint8_t> bmpFile(const int width, const int height, const int bits, const int compression, const int usedColors, const std::vector<uint8_t>& extra, const std::vector<uint8_t>& rows) {
    std::vector<uint8_t> file{'B', 'M'};
    const auto offset = static_cast<uint32_t>(54 + extra.size());
    append32(file, static_cast<uint32_t>(offset + rows.size()));
    append32(file, 0);
    append32(file, offset);
    append32(file, 40);
    append32(file, static_cast<uint32_t>(width));
    append32(file, static_cast<uint32_t>(height));
    append16(file, 1);
    append16(file, static_cast<uint32_t>(bits));
    append32(file, static_cast<uint32_t>(compression));
    append32(file, 0);
    append32(file, 0);
    append32(file, 0);
    append32(file, static_cast<uint32_t>(usedColors));
    append32(file, 0);
    append(file, extra);
    append(file, rows);
    return file;
}

// RGB pixels as they are loaded, before any watermark
// 8-bit RGB PNG, optionally with the first pixel's color as the transparent one
std::vector<uint8_t> pngFile(const std::vector<uint8_t>& rgb, const int width, const int height, const bool interlaced, const bool transparent) {
    std::vector<uint8_t> bytes;
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png_create_info_struct(png);
    png_set_write_fn(
        png, &bytes,
        [](png_structp writer, png_bytep data, const png_size_t size) {
            auto& output = *static_cast<std::vector<uint8_t>*>(png_get_io_ptr(writer));
            output.insert(output.end(), data, data + size);
        },
        nullptr);
    png_set_IHDR(png, info, width, height, 8, PNG_COLOR_TYPE_RGB, interlaced ? PNG_INTERLACE_ADAM7 : PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_color_16 color{};
    color.red = rgb[0];
    color.green = rgb[1];
    color.blue = rgb[2];
    if (transparent)
        png_set_tRNS(png, info, nullptr, 0, &color);
    std::vector<png_bytep> rows;
    for (int y = 0; y < height; ++y)
        rows.push_back(const_cast<png_bytep>(rgb.data()) + static_cast<size_t>(y) * width * 3);
    png_write_info(png, info);
    png_write_image(png, rows.data());
    png_write_end(png, info);
    png_destroy_write_struct(&png, &info);
    return bytes;
}

OriginalPixelData loadedPixels(const fs::path& path) {
    ImageHandle image = createImageSession(defaultPassword, defaultP, defaultPsnr);
    loadImage(image.get(), path.string(), true);
    return takeOriginalPixelData(image.get());
}

void expectLoads(const fs::path& path, const std::vector<uint8_t>& expected, const int width, const int height, const int channels = 3) {
    const OriginalPixelData loaded = loadedPixels(path);
    EXPECT_EQ(loaded.width, width) << path.filename();
    EXPECT_EQ(loaded.height, height) << path.filename();
    EXPECT_EQ(loaded.channels, channels) << path.filename();
    EXPECT_TRUE(loaded.pixels == expected) << path.filename();
}

// look up one key in a parsed option dictionary, empty when absent
std::string dictValue(const video_utils::ParsedEncodeOptions& parsed, const char* key) {
    const AVDictionaryEntry* entry = av_dict_get(parsed.dictionary.get(), key, nullptr, 0);
    return entry != nullptr ? entry->value : "";
}

// baseline settings for the video tests
VideoSettings makeVideoSettings(const std::string& input) {
    VideoSettings settings{};
    settings.videoFile = input;
    settings.watermarkPassword = defaultPassword;
    settings.p = defaultP;
    settings.psnr = 30.0f; // lower on purpose, to preserve watermark a bit more when re-encoding
    settings.watermarkInterval = 1;
    settings.useHwDecoder = false;
    settings.useHwEncoder = false;
    settings.encodeOptions = "-c:v libx265 -preset ultrafast -crf 20";
    return settings;
}

// textured fixture sample on 8-bit scale, 10-bit fixtures store times 4 for exact 8-bit reduction
int fixtureSample(const int plane, const int row, const int col, const int index) { return 64 + ((col * 3 + row * 2 + index * 7 + plane * 29) % 128); }

// HDR fixtures use one uniform frame, SDR regression clip uses 100 textured frames
void writeVideoFixture(const fs::path& path, const bool deep, const AVColorTransferCharacteristic transfer, const bool textured = false, const char* encoderName = nullptr,
    const AVPixelFormat sourceFormat = AV_PIX_FMT_NONE, const AVColorRange colorRange = AVCOL_RANGE_MPEG, const std::initializer_list<std::pair<const char*, const char*>> encoderOverrides = {},
    const bool coloredChroma = false, const std::pair<int, int> texturedSize = {320, 180}, const video_utils::FieldOrder fields = video_utils::FieldOrder::Progressive) {
    using namespace video_utils;
    AVFormatContext* rawOutput = nullptr;
    checkAv(avformat_alloc_output_context2(&rawOutput, nullptr, "matroska", path.string().c_str()), "Allocate fixture muxer");
    AVOutputFormatContextPtr output(rawOutput);
    const AVCodec* codec = encoderName ? avcodec_find_encoder_by_name(encoderName) : avcodec_find_encoder(AV_CODEC_ID_FFV1);
    AVCodecContextPtr encoder(avcodec_alloc_context3(codec));
    if (!encoder)
        throw std::runtime_error("Allocate fixture encoder");
    encoder->width = textured ? texturedSize.first : 16;
    encoder->height = textured ? texturedSize.second : 16;
    encoder->time_base = {1, 30};
    encoder->framerate = {30, 1};
    encoder->pix_fmt = sourceFormat != AV_PIX_FMT_NONE ? sourceFormat : (deep ? AV_PIX_FMT_YUV420P10LE : AV_PIX_FMT_YUV420P);
    encoder->color_range = colorRange;
    if (transfer != AVCOL_TRC_UNSPECIFIED) {
        encoder->color_primaries = transfer == AVCOL_TRC_BT709 ? AVCOL_PRI_BT709 : AVCOL_PRI_BT2020;
        encoder->color_trc = transfer;
        encoder->colorspace = transfer == AVCOL_TRC_BT709 ? AVCOL_SPC_BT709 : AVCOL_SPC_BT2020_NCL;
    }
    if (fields != FieldOrder::Progressive) {
        encoder->flags |= AV_CODEC_FLAG_INTERLACED_DCT | AV_CODEC_FLAG_INTERLACED_ME;
        encoder->field_order = fields == FieldOrder::TopFirst ? AV_FIELD_TT : AV_FIELD_BB;
    }
    if (output->oformat->flags & AVFMT_GLOBALHEADER)
        encoder->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    AVDictionary* encoderOptions = nullptr;
    if (encoderName && std::string_view(encoderName) == "libsvtav1") {
        av_dict_set(&encoderOptions, "preset", "12", 0);
        av_dict_set(&encoderOptions, "svtav1-params", "lp=2", 0);
    }
    if (encoderName && std::string_view(encoderName) == "libx265" && transfer == AVCOL_TRC_SMPTE2084)
        av_dict_set(&encoderOptions, "x265-params", "hdr10=1:max-cll=4000,400", 0);
    for (const auto& [key, value] : encoderOverrides)
        av_dict_set(&encoderOptions, key, value, 0);
    const int encoderStatus = avcodec_open2(encoder.get(), codec, &encoderOptions);
    av_dict_free(&encoderOptions);
    checkAv(encoderStatus, "Open fixture encoder");
    AVStream* stream = avformat_new_stream(output.get(), nullptr);
    if (!stream)
        throw std::runtime_error("Allocate fixture stream");
    stream->time_base = encoder->time_base;
    stream->avg_frame_rate = encoder->framerate;
    checkAv(avcodec_parameters_from_context(stream->codecpar, encoder.get()), "Copy fixture encoder parameters");
    checkAv(avio_open(&output->pb, path.string().c_str(), AVIO_FLAG_WRITE), "Open fixture output");
    checkAv(avformat_write_header(output.get(), nullptr), "Write fixture header");
    AVFramePtr frame(av_frame_alloc());
    if (!frame)
        throw std::runtime_error("Allocate fixture frame");
    frame->format = encoder->pix_fmt;
    frame->width = encoder->width;
    frame->height = encoder->height;
    frame->pts = 0;
    frame->duration = 1;
    frame->sample_aspect_ratio = {1, 1};
    frame->color_range = encoder->color_range;
    frame->color_primaries = encoder->color_primaries;
    frame->color_trc = encoder->color_trc;
    frame->colorspace = encoder->colorspace;
    if (fields != FieldOrder::Progressive)
        frame->flags |= AV_FRAME_FLAG_INTERLACED | (fields == FieldOrder::TopFirst ? AV_FRAME_FLAG_TOP_FIELD_FIRST : 0);
    checkAv(av_frame_get_buffer(frame.get(), 32), "Allocate fixture pixels");
    AVPacketPtr packet(av_packet_alloc());
    if (!packet)
        throw std::runtime_error("Allocate fixture packet");
    const auto drain = [&] {
        int status;
        while ((status = avcodec_receive_packet(encoder.get(), packet.get())) >= 0) {
            av_packet_rescale_ts(packet.get(), encoder->time_base, stream->time_base);
            packet->stream_index = stream->index;
            checkAv(av_interleaved_write_frame(output.get(), packet.get()), "Write fixture packet");
        }
        if (status != AVERROR_EOF && status != AVERROR(EAGAIN))
            checkAv(status, "Drain fixture encoder");
    };
    const auto* descriptor = av_pix_fmt_desc_get(encoder->pix_fmt);
    for (int index = 0; index < (textured ? 100 : 1); ++index) {
        checkAv(av_frame_make_writable(frame.get()), "Make fixture frame writable");
        frame->pts = index;
        for (int plane = 0; plane < 3; ++plane) {
            const int width = plane == 0 ? frame->width : AV_CEIL_RSHIFT(frame->width, descriptor->log2_chroma_w);
            const int height = plane == 0 ? frame->height : AV_CEIL_RSHIFT(frame->height, descriptor->log2_chroma_h);
            for (int row = 0; row < height; ++row)
                for (int col = 0; col < width; ++col) {
                    // the second field shows a later moment
                    const int moment = index + (fields != FieldOrder::Progressive && (row & 1) == rebuiltRowParity(fields) ? 5 : 0);
                    const int value = textured && (plane == 0 || transfer != AVCOL_TRC_BT709 || coloredChroma) ? fixtureSample(plane, row, col, moment) : 128;
                    auto* line = frame->data[plane] + row * frame->linesize[plane];
                    if (deep)
                        reinterpret_cast<uint16_t*>(line)[col] = static_cast<uint16_t>(value * 4);
                    else
                        line[col] = static_cast<uint8_t>(value);
                }
        }
        checkAv(avcodec_send_frame(encoder.get(), frame.get()), "Encode fixture frame");
        drain();
    }
    checkAv(avcodec_send_frame(encoder.get(), nullptr), "Flush fixture encoder");
    drain();
    checkAv(av_write_trailer(output.get()), "Write fixture trailer");
    checkAv(avio_closep(&output->pb), "Close fixture file");
}

const fs::path& shortVideoFixture() {
    struct Fixture {
        fs::path directory = fs::temp_directory_path() / ("watermarking-video-fixture-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::path path = directory / "textured-10bit.mkv";
        Fixture() {
            fs::create_directories(directory);
            writeVideoFixture(path, true, AVCOL_TRC_BT709, true);
        }
        ~Fixture() {
            std::error_code error;
            fs::remove_all(directory, error);
        }
    };
    static const Fixture fixture;
    return fixture.path;
}

// rawvideo rejects undersized packets without losing container framing
void writeRawPacketFixture(
    const fs::path& path, const std::vector<bool>& corruptPackets, const std::initializer_list<std::pair<const char*, const char*>> metadata = {}, const std::vector<bool>& flatPackets = {}) {
    using namespace video_utils;
    AVFormatContext* rawOutput = nullptr;
    checkAv(avformat_alloc_output_context2(&rawOutput, nullptr, "nut", path.string().c_str()), "Allocate packet fixture muxer");
    AVOutputFormatContextPtr output(rawOutput);
    AVStream* stream = avformat_new_stream(output.get(), nullptr);
    if (!stream)
        throw std::runtime_error("Allocate packet fixture stream");
    stream->time_base = {1, 30};
    stream->avg_frame_rate = {30, 1};
    stream->codecpar->codec_type = AVMEDIA_TYPE_VIDEO;
    stream->codecpar->codec_id = AV_CODEC_ID_RAWVIDEO;
    stream->codecpar->format = AV_PIX_FMT_YUV420P;
    stream->codecpar->codec_tag = avcodec_pix_fmt_to_codec_tag(AV_PIX_FMT_YUV420P);
    stream->codecpar->width = 96;
    stream->codecpar->height = 64;
    for (const auto& [key, value] : metadata)
        checkAv(av_dict_set(&stream->metadata, key, value, 0), "Set packet fixture metadata");
    checkAv(avio_open(&output->pb, path.string().c_str(), AVIO_FLAG_WRITE), "Open packet fixture output");
    checkAv(avformat_write_header(output.get(), nullptr), "Write packet fixture header");
    AVPacketPtr packet(av_packet_alloc());
    if (!packet)
        throw std::runtime_error("Allocate packet fixture packet");
    for (size_t index = 0; index < corruptPackets.size(); ++index) {
        checkAv(av_new_packet(packet.get(), corruptPackets[index] ? 1 : 96 * 64 * 3 / 2), "Allocate packet fixture pixels");
        const bool flat = index < flatPackets.size() && flatPackets[index];
        for (int sample = 0; sample < packet->size; ++sample)
            packet->data[sample] = static_cast<uint8_t>(flat ? 64 : 64 + (sample % 128));
        packet->pts = packet->dts = av_rescale_q(static_cast<int64_t>(index), AVRational{1, 30}, stream->time_base);
        packet->duration = av_rescale_q(1, AVRational{1, 30}, stream->time_base);
        packet->stream_index = stream->index;
        packet->flags = AV_PKT_FLAG_KEY;
        checkAv(av_interleaved_write_frame(output.get(), packet.get()), "Write packet fixture packet");
    }
    checkAv(av_write_trailer(output.get()), "Write packet fixture trailer");
    checkAv(avio_closep(&output->pb), "Close packet fixture output");
}

// inspect the first decoded sample and transfer tag to verify HDR conversion
std::pair<int, AVColorTransferCharacteristic> firstVideoLuma(const fs::path& path, video_utils::AVFramePtr* decoded = nullptr) {
    using namespace video_utils;
    AVFormatContext* rawInput = nullptr;
    checkAv(avformat_open_input(&rawInput, path.string().c_str(), nullptr, nullptr), "Open test video");
    AVFormatContextPtr input(rawInput);
    checkAv(avformat_find_stream_info(input.get(), nullptr), "Read test video streams");
    const int index = av_find_best_stream(input.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    checkAv(index, "Find test video stream");
    const auto* parameters = input->streams[index]->codecpar;
    const auto* codec = avcodec_find_decoder(parameters->codec_id);
    AVCodecContextPtr decoder(avcodec_alloc_context3(codec));
    if (!decoder)
        throw std::runtime_error("Allocate test decoder");
    checkAv(avcodec_parameters_to_context(decoder.get(), parameters), "Copy test decoder parameters");
    checkAv(avcodec_open2(decoder.get(), codec, nullptr), "Open test decoder");
    AVPacketPtr packet(av_packet_alloc());
    AVFramePtr frame(av_frame_alloc());
    if (!packet || !frame)
        throw std::runtime_error("Allocate test decode buffers");
    while (true) {
        const int read = av_read_frame(input.get(), packet.get());
        if (read != AVERROR_EOF)
            checkAv(read, "Read test packet");
        if (read == AVERROR_EOF || packet->stream_index == index) {
            checkAv(avcodec_send_packet(decoder.get(), read == AVERROR_EOF ? nullptr : packet.get()), "Decode test packet");
            if (avcodec_receive_frame(decoder.get(), frame.get()) == 0) {
                if (frame->format != AV_PIX_FMT_YUV420P && frame->format != AV_PIX_FMT_YUV422P && frame->format != AV_PIX_FMT_YUV444P)
                    throw std::runtime_error("Expected normalized 8-bit planar YUV output");
                const auto result = std::pair{static_cast<int>(frame->data[0][0]), parameters->color_trc};
                if (decoded)
                    *decoded = std::move(frame);
                return result;
            }
        }
        if (read == AVERROR_EOF)
            throw std::runtime_error("Test video produced no frame");
        av_packet_unref(packet.get());
    }
}

// every frame of an 8-bit planar YUV video, planes packed without row padding
struct DecodedVideo {
    AVPixelFormat format = AV_PIX_FMT_NONE;
    AVColorRange range = AVCOL_RANGE_UNSPECIFIED;
    AVColorSpace matrix = AVCOL_SPC_UNSPECIFIED;
    bool interlaced = false;
    int width = 0;
    int height = 0;
    int chromaWidth = 0;
    int chromaHeight = 0;
    std::vector<std::array<std::vector<uint8_t>, 3>> frames;
};

DecodedVideo decodeVideoPlanes(const fs::path& path) {
    using namespace video_utils;
    AVFormatContext* rawInput = nullptr;
    checkAv(avformat_open_input(&rawInput, path.string().c_str(), nullptr, nullptr), "Open test video");
    AVFormatContextPtr input(rawInput);
    checkAv(avformat_find_stream_info(input.get(), nullptr), "Read test video streams");
    const int index = av_find_best_stream(input.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    checkAv(index, "Find test video stream");
    const auto* parameters = input->streams[index]->codecpar;
    const auto* codec = avcodec_find_decoder(parameters->codec_id);
    AVCodecContextPtr decoder(avcodec_alloc_context3(codec));
    if (!decoder)
        throw std::runtime_error("Allocate test decoder");
    checkAv(avcodec_parameters_to_context(decoder.get(), parameters), "Copy test decoder parameters");
    checkAv(avcodec_open2(decoder.get(), codec, nullptr), "Open test decoder");
    AVPacketPtr packet(av_packet_alloc());
    AVFramePtr frame(av_frame_alloc());
    if (!packet || !frame)
        throw std::runtime_error("Allocate test decode buffers");
    DecodedVideo video;
    const auto receive = [&] {
        while (avcodec_receive_frame(decoder.get(), frame.get()) == 0) {
            const auto* descriptor = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(frame->format));
            if (!descriptor || descriptor->nb_components != 3 || !(descriptor->flags & AV_PIX_FMT_FLAG_PLANAR) || descriptor->comp[0].depth != 8 || (descriptor->flags & AV_PIX_FMT_FLAG_RGB))
                throw std::runtime_error("Expected 8-bit planar YUV frames");
            if (video.frames.empty()) {
                video.format = static_cast<AVPixelFormat>(frame->format);
                video.range = frame->color_range;
                video.matrix = parameters->color_space;
                video.width = frame->width;
                video.height = frame->height;
                video.chromaWidth = AV_CEIL_RSHIFT(frame->width, descriptor->log2_chroma_w);
                video.chromaHeight = AV_CEIL_RSHIFT(frame->height, descriptor->log2_chroma_h);
            }
            if (frame->format != video.format || frame->width != video.width || frame->height != video.height)
                throw std::runtime_error("Video frame layout changed");
            video.interlaced |= (frame->flags & AV_FRAME_FLAG_INTERLACED) != 0;
            auto& planes = video.frames.emplace_back();
            for (int plane = 0; plane < 3; ++plane) {
                const int width = plane == 0 ? video.width : video.chromaWidth, height = plane == 0 ? video.height : video.chromaHeight;
                for (int row = 0; row < height; ++row)
                    planes[plane].insert(planes[plane].end(), frame->data[plane] + row * frame->linesize[plane], frame->data[plane] + row * frame->linesize[plane] + width);
            }
        }
    };
    while (av_read_frame(input.get(), packet.get()) >= 0) {
        if (packet->stream_index == index) {
            checkAv(avcodec_send_packet(decoder.get(), packet.get()), "Decode test packet");
            receive();
        }
        av_packet_unref(packet.get());
    }
    checkAv(avcodec_send_packet(decoder.get(), nullptr), "Flush test decoder");
    receive();
    return video;
}

// copies the packets of a 30 fps video, "frameTime" gives the new time of each frame in 1/30000 seconds
void remuxVideo(const fs::path& source, const fs::path& path, const std::function<int64_t(int64_t)>& frameTime) {
    using namespace video_utils;
    AVFormatContext* rawInput = nullptr;
    checkAv(avformat_open_input(&rawInput, source.string().c_str(), nullptr, nullptr), "Open remux source");
    AVFormatContextPtr input(rawInput);
    checkAv(avformat_find_stream_info(input.get(), nullptr), "Read remux source streams");
    AVFormatContext* rawOutput = nullptr;
    checkAv(avformat_alloc_output_context2(&rawOutput, nullptr, nullptr, path.string().c_str()), "Allocate remuxer");
    AVOutputFormatContextPtr output(rawOutput);
    AVStream* stream = avformat_new_stream(output.get(), nullptr);
    if (!stream)
        throw std::runtime_error("Allocate remux stream");
    checkAv(avcodec_parameters_copy(stream->codecpar, input->streams[0]->codecpar), "Copy remux parameters");
    stream->codecpar->codec_tag = 0;
    // an undeclared rate is guessed from the timestamps, far above what encoders accept
    stream->avg_frame_rate = input->streams[0]->avg_frame_rate;
    stream->time_base = {1, 30000};
    checkAv(avio_open(&output->pb, path.string().c_str(), AVIO_FLAG_WRITE), "Open remux output");
    checkAv(avformat_write_header(output.get(), nullptr), "Write remux header");
    AVPacketPtr packet(av_packet_alloc());
    if (!packet)
        throw std::runtime_error("Allocate remux packet");
    // Matroska stores no dts, the reorder delay of the stream gives it
    for (int64_t decoded = 0; av_read_frame(input.get(), packet.get()) >= 0; ++decoded) {
        // times are rounded to milliseconds, whole frame numbers keep them exact
        const int64_t frame = av_rescale_q(packet->pts, input->streams[0]->time_base, AVRational{1, 30});
        packet->pts = frameTime(frame);
        packet->dts = frameTime(decoded - input->streams[0]->codecpar->video_delay);
        packet->duration = frameTime(frame + 1) - packet->pts;
        packet->pos = -1;
        av_packet_rescale_ts(packet.get(), AVRational{1, 30000}, stream->time_base);
        checkAv(av_interleaved_write_frame(output.get(), packet.get()), "Write remux packet");
    }
    checkAv(av_write_trailer(output.get()), "Write remux trailer");
    checkAv(avio_closep(&output->pb), "Close remux output");
}

#if defined(_USE_GPU_)
// presentation times of the video packets in milliseconds, in display order
std::vector<int64_t> presentationTimes(const fs::path& path) {
    using namespace video_utils;
    AVFormatContext* rawInput = nullptr;
    checkAv(avformat_open_input(&rawInput, path.string().c_str(), nullptr, nullptr), "Open timed video");
    AVFormatContextPtr input(rawInput);
    AVPacketPtr packet(av_packet_alloc());
    if (!packet)
        throw std::runtime_error("Allocate timing packet");
    std::vector<int64_t> times;
    while (av_read_frame(input.get(), packet.get()) >= 0) {
        times.push_back(av_rescale_q(packet->pts, input->streams[packet->stream_index]->time_base, AVRational{1, 1000}));
        av_packet_unref(packet.get());
    }
    std::sort(times.begin(), times.end());
    return times;
}
#endif

// the deinterlacing rule in plain arithmetic: samples outside both kept neighbors blend into the best matching direction
int deinterlacedSample(const std::function<int(int, int)>& sample, const int x, const int y, const int width, const int height, const int depth) {
    if (y == 0 || y == height - 1)
        return height == 1 ? sample(x, y) : sample(x, y == 0 ? 1 : y - 1);
    const double scale = 1 << (depth - 8);
    const auto above = [&](const int column) { return sample(std::clamp(column, 0, width - 1), y - 1); };
    const auto below = [&](const int column) { return sample(std::clamp(column, 0, width - 1), y + 1); };
    const int woven = sample(x, y);
    double bestCost = std::numeric_limits<double>::max(), spatial = 0;
    for (int slant = -2; slant <= 2; ++slant) {
        double cost = 6 * scale * std::abs(slant);
        for (int tap = -1; tap <= 1; ++tap)
            cost += std::abs(above(x + slant + tap) - below(x - slant + tap));
        if (cost < bestCost) {
            bestCost = cost;
            spatial = (above(x + slant) + below(x - slant)) / 2.0;
        }
    }
    const double overshoot = std::max(std::min(above(x), below(x)) - woven, woven - std::max(above(x), below(x)));
    const double weight = std::clamp((overshoot - 4 * scale) / (8 * scale), 0.0, 1.0);
    return static_cast<int>(std::floor(woven + ((spatial - woven) * weight) + 0.5));
}

// deinterlaces every plane of a decoded 8-bit video
void deinterlaceReference(DecodedVideo& video, const video_utils::FieldOrder order) {
    for (auto& planes : video.frames)
        for (int plane = 0; plane < 3; ++plane) {
            const int width = plane == 0 ? video.width : video.chromaWidth, height = plane == 0 ? video.height : video.chromaHeight;
            const std::vector<uint8_t> woven = planes[plane];
            const auto sample = [&](const int x, const int y) { return static_cast<int>(woven[static_cast<size_t>(y) * width + x]); };
            for (int y = video_utils::rebuiltRowParity(order); y < height; y += 2)
                for (int x = 0; x < width; ++x)
                    planes[plane][static_cast<size_t>(y) * width + x] = static_cast<uint8_t>(deinterlacedSample(sample, x, y, width, height, 8));
        }
}

// lossless output against the expected frames: chroma always equal, luma changed only by the watermark on the selected frames
void expectWatermarkedFrames(const DecodedVideo& output, const DecodedVideo& expected, const int interval, const size_t firstFrame = 0) {
    ASSERT_EQ(output.frames.size() + firstFrame, expected.frames.size());
    ASSERT_EQ(output.format, expected.format);
    for (size_t index = 0; index < output.frames.size(); ++index) {
        const auto& actual = output.frames[index];
        const auto& reference = expected.frames[index + firstFrame];
        EXPECT_EQ(actual[0] != reference[0], index % interval == 0) << "luma of frame " << index;
        EXPECT_TRUE(actual[1] == reference[1] && actual[2] == reference[2]) << "chroma of frame " << index;
    }
}

// checks the watermarked output of a colored fixture: chroma as the source (8-bit scale), luma unchanged on the skipped frames,
// tolerance covers the rounding of a 10-bit reduction
void expectFixturePlanes(const DecodedVideo& video, const int interval, const int tolerance = 0) {
    ASSERT_EQ(video.frames.size(), 100);
    for (size_t index = 0; index < video.frames.size(); ++index) {
        std::array<int, 2> maximumError{}; // luma, chroma
        for (int plane = 0; plane < 3; ++plane) {
            const int width = plane == 0 ? video.width : video.chromaWidth, height = plane == 0 ? video.height : video.chromaHeight;
            for (int row = 0; row < height; ++row)
                for (int col = 0; col < width; ++col) {
                    const int error = std::abs(video.frames[index][plane][static_cast<size_t>(row) * width + col] - fixtureSample(plane, row, col, static_cast<int>(index)));
                    maximumError[plane == 0 ? 0 : 1] = std::max(maximumError[plane == 0 ? 0 : 1], error);
                }
        }
        EXPECT_LE(maximumError[1], tolerance) << "frame " << index;
        if (index % interval == 0)
            EXPECT_GT(maximumError[0], tolerance) << "frame " << index;
        else
            EXPECT_LE(maximumError[0], tolerance) << "frame " << index;
    }
}

// collect per-frame correlations from the public detection log
std::vector<float> capturedCorrelations(VideoSession* session, int& framesProcessed) {
    testing::internal::CaptureStdout();
    framesProcessed = detectVideo(session);
    const std::string output = testing::internal::GetCapturedStdout();
    std::vector<float> correlations;
    const std::regex pattern(R"(Correlation for frame: \d+: ([-+0-9.eE]+))");
    for (auto it = std::sregex_iterator(output.begin(), output.end(), pattern); it != std::sregex_iterator(); ++it)
        correlations.push_back(std::stof((*it)[1].str()));
    return correlations;
}

#if defined(_USE_OPENCL_)
void setPortableReductionOverride(const bool enabled) {
#ifdef _WIN32
    _putenv_s("WATERMARK_OPENCL_FORCE_PORTABLE_REDUCTIONS", enabled ? "1" : "");
#else
    if (enabled)
        setenv("WATERMARK_OPENCL_FORCE_PORTABLE_REDUCTIONS", "1", 1);
    else
        unsetenv("WATERMARK_OPENCL_FORCE_PORTABLE_REDUCTIONS");
#endif
}

// restore the caller's reduction override when a test leaves its scope
class PortableReductionOverrideGuard {
    std::optional<std::string> original;

  public:
    PortableReductionOverrideGuard() {
        if (const char* value = std::getenv("WATERMARK_OPENCL_FORCE_PORTABLE_REDUCTIONS"))
            original = value;
    }

    ~PortableReductionOverrideGuard() {
#ifdef _WIN32
        _putenv_s("WATERMARK_OPENCL_FORCE_PORTABLE_REDUCTIONS", original ? original->c_str() : "");
#else
        if (original)
            setenv("WATERMARK_OPENCL_FORCE_PORTABLE_REDUCTIONS", original->c_str(), 1);
        else
            unsetenv("WATERMARK_OPENCL_FORCE_PORTABLE_REDUCTIONS");
#endif
    }
};

struct ReductionPathResult {
    SessionPixelData pixels;
    float correlation = 0.0f;
};

// compare both embedding and detection across OpenCL reduction paths
ReductionPathResult runReductionPath(const int order = defaultP) {
    ImageHandle reductionSession = createImageSession(defaultPassword, order, defaultPsnr);
    loadImage(reductionSession.get(), colorImage.string());
    ReductionPathResult result;
    result.pixels = embedAndRead(reductionSession.get());
    prepareDetectionImage(reductionSession.get());
    result.correlation = detectEmbeddedBuffer(reductionSession.get());
    return result;
}
#endif
} // namespace

// give each test a loaded session and a temporary directory cleaned up afterward
class WatermarkTest : public ::testing::Test {
  protected:
    ImageHandle session{nullptr};
    fs::path tempDir;

    void SetUp() override {
        initializeEnvironment(0);
        const auto uniqueId = std::chrono::steady_clock::now().time_since_epoch().count();
        tempDir = fs::temp_directory_path() / ("watermarking-thesis-tests-" + std::to_string(uniqueId));
        fs::create_directories(tempDir);
        session = createImageSession(defaultPassword, defaultP, defaultPsnr);
        loadImage(session.get(), colorImage.string());
    }

    void TearDown() override {
        session.reset();
        std::error_code ignored;
        fs::remove_all(tempDir, ignored);
    }
};

#if defined(_USE_OPENCL_)
// the first test, later ones already gave the device a context for video
TEST(OpenCLContextTest, ImageOnlyContextsWorkNextToVideoContexts) {
    const auto embedded = [](ImageSession* session) {
        loadImage(session, colorImage.string());
        return embedAndRead(session).pixels;
    };
    OclQueueManager::initialize(0, nullptr, false);
    ImageHandle early = createImageSession(defaultPassword, defaultP, defaultPsnr);
    const auto expected = embedded(early.get());
    OclQueueManager::initialize(0);
    const auto video = OclQueueManager::current();
    EXPECT_TRUE(embedded(early.get()) == expected);
    ImageHandle late = createImageSession(defaultPassword, defaultP, defaultPsnr);
    EXPECT_TRUE(embedded(late.get()) == expected);
    OclQueueManager::initialize(0, nullptr, false);
    EXPECT_EQ(OclQueueManager::current(), video);
}
#endif

#if defined(_USE_OPENCL_)
TEST(VideoDeviceIdentityTest, MatchesPhysicalDevicesRatherThanEnumerationIndices) {
    using namespace video_utils;
    VideoDeviceIdentity first, second, unknown;
    first.uuid = std::array<uint8_t, 16>{1};
    second.uuid = std::array<uint8_t, 16>{2};
    EXPECT_EQ(matchingVideoDevice(first, std::array{second, first}), 1U);
    EXPECT_EQ(matchingVideoDevice(second, std::array{second, first}), 0U);
    EXPECT_THROW(matchingVideoDevice(first, std::array{first, first}), std::runtime_error);
    EXPECT_THROW(matchingVideoDevice(unknown, std::array{first, second}), std::runtime_error);
    first = {};
    first.luid = std::array<uint8_t, 8>{7};
    first.nodeMask = 1;
    second = first;
    second.nodeMask = 2;
    EXPECT_FALSE(sameVideoDevice(first, second));
    EXPECT_EQ(matchingVideoDevice(first, std::array{second, first}), 1U);
    first = {};
    first.domain = 0;
    first.bus = 3;
    first.slot = 2;
    first.function = 0;
    second = first;
    second.domain = 1;
    EXPECT_EQ(matchingVideoDevice(first, std::array{second, first}), 1U);
    first.domain.reset();
    EXPECT_THROW(matchingVideoDevice(first, std::array{second, second}), std::runtime_error);
}

TEST(VideoDeviceIdentityTest, SelectedOpenCLNvidiaDeviceCanOpenHostStagedNvenc) {
    using namespace video_utils;
    int checked = 0;
    const auto devices = getAvailableDevices();
    for (size_t index = 0; index < devices.size(); ++index) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(index)));
        const auto& device = OclQueueManager::getInstance().getDevice();
        if (device.getInfo<CL_DEVICE_VENDOR_ID>() != 0x10de)
            continue;
        OptionDict options;
        const int ordinal = bindHostNvencDevice(device(), options);
        OptionDict conflicting;
        av_dict_set(conflicting.ptr(), "gpu", std::to_string(ordinal + 1).c_str(), 0);
        EXPECT_THROW(bindHostNvencDevice(device(), conflicting), std::runtime_error);
        const auto* codec = avcodec_find_encoder_by_name("hevc_nvenc");
        ASSERT_TRUE(codec);
        AVCodecContextPtr encoder(avcodec_alloc_context3(codec));
        ASSERT_TRUE(encoder);
        encoder->width = 320;
        encoder->height = 180;
        encoder->pix_fmt = AV_PIX_FMT_YUV420P; // no hardware surfaces or interop context
        encoder->time_base = {1, 30};
        encoder->framerate = {30, 1};
        av_dict_set(options.ptr(), "preset", "p2", 0);
        ASSERT_GE(avcodec_open2(encoder.get(), codec, options.ptr()), 0);
        int64_t actual = -1;
        ASSERT_GE(av_opt_get_int(encoder->priv_data, "gpu", 0, &actual), 0);
        EXPECT_EQ(actual, ordinal);
        AVFramePtr frame(av_frame_alloc());
        frame->format = encoder->pix_fmt;
        frame->width = encoder->width;
        frame->height = encoder->height;
        ASSERT_GE(av_frame_get_buffer(frame.get(), 32), 0);
        for (int plane = 0; plane < 3; ++plane)
            for (int y = 0; y < (plane == 0 ? frame->height : frame->height / 2); ++y)
                std::memset(frame->data[plane] + y * frame->linesize[plane], 128, plane == 0 ? frame->width : frame->width / 2);
        AVPacketPtr packet(av_packet_alloc());
        int packets = 0;
        const auto receive = [&] {
            while (avcodec_receive_packet(encoder.get(), packet.get()) >= 0) {
                ++packets;
                av_packet_unref(packet.get());
            }
        };
        for (int i = 0; i < 4; ++i) {
            frame->pts = i;
            ASSERT_GE(avcodec_send_frame(encoder.get(), frame.get()), 0);
            receive();
        }
        ASSERT_GE(avcodec_send_frame(encoder.get(), nullptr), 0);
        receive();
        EXPECT_EQ(packets, 4);
        ++checked;
    }
    if (!checked)
        GTEST_SKIP() << "No NVIDIA OpenCL GPU";
}

// concurrent first use must publish complete programs for the active context
TEST(OpenCLCacheTest, ConcurrentColdProgramBuildsShareAValidProgram) {
    initializeEnvironment(0);
    const auto owner = OclQueueManager::current();
    std::vector<std::future<cl_context>> builders;
    for (int i = 0; i < 8; ++i)
        builders.push_back(std::async(std::launch::async, [owner] {
            OclQueueManager::bind(owner);
            const auto watermark = cl_utils::OpenCLKernelCache<9>::getProgram();
            const auto utility = cl_utils::UtilityKernelCache::getProgram();
            const auto generation = cl_utils::GenerationKernelCache::getProgram();
            const auto context = watermark.getInfo<CL_PROGRAM_CONTEXT>();
            if (context != utility.getInfo<CL_PROGRAM_CONTEXT>() || context != generation.getInfo<CL_PROGRAM_CONTEXT>())
                throw std::runtime_error("Program contexts differ");
            return context.get();
        }));
    for (auto& builder : builders)
        EXPECT_EQ(builder.get(), OclQueueManager::getInstance().getContextRaw());
}
#endif

TEST(WatermarkCryptoTest, Sha256MatchesPublishedVectors) {
    EXPECT_EQ(hexDigest(WatermarkCrypto::sha256("")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(hexDigest(WatermarkCrypto::sha256("abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

// the AVX2 (and AVX-512) Box-Muller transforms are the reference transform, bit for bit, for every input
TEST(WatermarkCryptoTest, VectorBoxMullerMatchesTheScalarReferenceForEveryInput) {
    const std::vector<uint32_t> pairs = everyRandomPair();
    std::vector<std::array<uint64_t, 8>> blocks(pairs.size() / 8);
    for (size_t i = 0; i < pairs.size(); ++i)
        blocks[i / 8][i % 8] = (static_cast<uint64_t>(pairs[i]) << 40) | ((i * 0x9E3779B97F4A7C15ull) >> 24);
    const std::vector<float> expected = referenceBoxMuller(pairs);

    std::vector<float> vector2(pairs.size());
    for (size_t block = 0; block < blocks.size(); block += 2)
        WatermarkCrypto::generateBoxMullerNormalBlockPair(blocks[block], blocks[block + 1], vector2.data() + (block * 8));
    EXPECT_EQ(bitDifferences(vector2, expected), "") << "AVX2";
#if defined(__AVX512F__)
    std::vector<float> vector4(pairs.size());
    for (size_t block = 0; block < blocks.size(); block += 4)
        WatermarkCrypto::generateBoxMullerNormalBlockQuad(blocks.data() + block, vector4.data() + (block * 8));
    EXPECT_EQ(bitDifferences(vector4, expected), "") << "AVX-512";
#endif
}

// the CPU generation (vector ChaCha20 and Box-Muller, the scalar tail) is the scalar reference, partial last blocks included
TEST(WatermarkCryptoTest, HostWatermarkMatchesTheScalarReference) {
    const std::array<uint32_t, 16> baseState = WatermarkCrypto::computeBaseState(defaultPassword);
    for (const int64_t numElements : {1, 7, 8, 9, 63, 64, 65, 127, 129, 136, 324, 1000, 12293, 3840 * 2160}) {
        const auto host = WatermarkCrypto::generateHalfWatermark(baseState, numElements);
        const std::vector<uint16_t> hostBits(host.get(), host.get() + numElements);
        EXPECT_EQ(bitDifferences(hostBits, referenceWatermark(baseState, numElements)), "") << numElements << " values";
    }
}

#if defined(_USE_EIGEN_)
TEST(WatermarkCryptoTest, EigenExpandsFiniteHalfValuesExactly) {
    uint16_t bits[Simd::lanes];
    float actual[Simd::lanes];
    for (unsigned first = 0; first < 65536; first += Simd::lanes) {
        for (int i = 0; i < Simd::lanes; ++i)
            bits[i] = static_cast<uint16_t>(first + i);
        Simd::store(actual, Simd::loadHalf(bits));
        for (int i = 0; i < Simd::lanes; ++i)
            if ((bits[i] & 0x7c00) != 0x7c00)
                EXPECT_EQ(std::bit_cast<uint32_t>(actual[i]), std::bit_cast<uint32_t>(HalfFloat::toFloat(bits[i])));
    }
}
#endif

#if defined(_USE_CUDA_) || defined(_USE_OPENCL_)
// the Box-Muller transform of the device generation kernel is the CPU reference, bit for bit, for every input
TEST(WatermarkGenerationTest, DeviceBoxMullerMatchesTheCpuForEveryInput) {
    const std::vector<uint32_t> pairs = everyRandomPair();
    const std::vector<float> expected = referenceBoxMuller(pairs);
    forEachDevice([&](const std::string& device) { EXPECT_EQ(bitDifferences(deviceBoxMuller(pairs), expected), "") << device; });
}

// the watermark generated on the device is the CPU watermark, partial last blocks included
TEST(WatermarkGenerationTest, DeviceWatermarkMatchesTheCpu) {
    const std::array<uint32_t, 16> baseState = WatermarkCrypto::computeBaseState(defaultPassword);
    forEachDevice([&](const std::string& device) {
        for (const int64_t numElements : {1, 7, 8, 9, 63, 64, 65, 129, 324, 1920 * 1080 + 5, 3840 * 2160}) {
            const auto host = WatermarkCrypto::generateHalfWatermark(baseState, numElements);
            const std::vector<uint16_t> hostBits(host.get(), host.get() + numElements);
            EXPECT_EQ(bitDifferences(deviceWatermark(baseState, numElements), hostBits), "") << device << ", " << numElements << " values";
        }
    });
}
#endif

#if defined(_USE_OPENCL_)
TEST(OpenCLHalfTest, SelectedConversionMatchesHostAtEveryHalfAndRoundingBoundary) {
    PortableReductionOverrideGuard restoreOverride;
    setPortableReductionOverride(false);
    std::vector<float> values;
    for (uint32_t bits = 0; bits < 0x10000u; ++bits)
        values.push_back(HalfFloat::toFloat(static_cast<uint16_t>(bits)));
    for (uint32_t bits = 0; bits < 0x7C00u; ++bits) {
        const float midpoint = bits == 0x7BFFu ? 65520.0f : 0.5f * (HalfFloat::toFloat(static_cast<uint16_t>(bits)) + HalfFloat::toFloat(static_cast<uint16_t>(bits + 1)));
        for (const float value : {midpoint, -midpoint}) {
            values.push_back(value);
            values.push_back(std::nextafter(value, std::numeric_limits<float>::infinity()));
            values.push_back(std::nextafter(value, -std::numeric_limits<float>::infinity()));
        }
    }
    uint32_t state = 2026;
    for (int i = 0; i < 100000; ++i) {
        state = state * 1664525u + 1013904223u;
        values.push_back(std::bit_cast<float>(state));
    }
    std::vector<uint16_t> expected(values.size());
    std::transform(values.begin(), values.end(), expected.begin(), HalfFloat::fromFloat);
    forEachDevice([&](const std::string& name) {
        auto& manager = OclQueueManager::getInstance();
        const auto selected = cl_utils::OpenCLKernelCache<3>::getProgram();
        const std::string options = cl_utils::usesNativeHalfStorage(selected) ? "-cl-std=CL1.2 -DWM_NATIVE_HALF_STORAGE=1" : "-cl-std=CL1.2";
        cl::Program program(manager.getContext(), halfKernels + R"CLC(
            __kernel void convert_test(__global const float* input, __global ushort* output, int n) {
                int i = get_global_id(0);
                if (i < n) output[i] = toHalfBits(input[i]);
            }
        )CLC");
        program.build(manager.getDevice(), options.c_str());
        const int count = static_cast<int>(values.size());
        const OclArray<float> input(count, 1, values.data(), manager.getQueueRaw());
        const OclArray<uint16_t> output(count, manager.getQueueRaw());
        const auto kernel = cl_utils::KernelBuilder(program, "convert_test").args(input.clBuffer(), output.clBuffer(), count).build();
        manager.getQueue().enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(cl_utils::roundUp(count, 64)), cl::NDRange(64));
        std::vector<uint16_t> actual(values.size());
        output.toHost(actual.data());
        EXPECT_EQ(bitDifferences(actual, expected), "") << name;
    });
}

TEST(OpenCLReductionTest, AvailableDevicesMatchForcedPortableResults) {
    PortableReductionOverrideGuard restoreOverride;
    const std::vector<std::string> devices = getAvailableDevices();
    ASSERT_FALSE(devices.empty());

    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        setPortableReductionOverride(false);
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex))) << devices[deviceIndex];
        buildOpenCLKernels(); // every documented prediction order must compile on every device
        for (const int order : {3, 5, 7, 9}) {
            SCOPED_TRACE(std::format("{} p={}", devices[deviceIndex], order));
            setPortableReductionOverride(false);
            const cl::Program selectedProgram = cl_utils::OpenCLKernelCache<defaultP>::getProgram();
            const cl_utils::ReductionMode selectedMode = cl_utils::reductionMode(selectedProgram);
            const ReductionPathResult selected = runReductionPath(order);
            EXPECT_TRUE(std::isfinite(selected.correlation)) << devices[deviceIndex];
            EXPECT_GT(selected.correlation, 0.5f) << devices[deviceIndex];

            if (selectedMode == cl_utils::ReductionMode::Portable)
                continue;

            setPortableReductionOverride(true);
            const cl::Program portableProgram = cl_utils::OpenCLKernelCache<defaultP>::getProgram();
            ASSERT_EQ(cl_utils::reductionMode(portableProgram), cl_utils::ReductionMode::Portable) << devices[deviceIndex];
            const ReductionPathResult portable = runReductionPath(order);
            EXPECT_EQ(selected.pixels.width, portable.pixels.width) << devices[deviceIndex];
            EXPECT_EQ(selected.pixels.height, portable.pixels.height) << devices[deviceIndex];
            EXPECT_EQ(selected.pixels.channels, portable.pixels.channels) << devices[deviceIndex];
            ASSERT_EQ(selected.pixels.pixels.size(), portable.pixels.pixels.size());
            int maxDifference = 0;
            size_t different = 0;
            for (size_t i = 0; i < selected.pixels.pixels.size(); ++i) {
                const int delta = std::abs(static_cast<int>(selected.pixels.pixels[i]) - portable.pixels.pixels[i]);
                maxDifference = std::max(maxDifference, delta);
                different += delta != 0;
            }
            std::cout << devices[deviceIndex] << ": " << different << " changed pixels, max difference " << maxDifference << ", correlation difference "
                      << std::abs(selected.correlation - portable.correlation) << '\n';
            // different floating-point reduction trees can cross an 8-bit rounding
            // boundary, shift-sum references verify accuracy
            EXPECT_LE(maxDifference, 1) << devices[deviceIndex];
            EXPECT_NEAR(selected.correlation, portable.correlation, 1.0e-4f) << devices[deviceIndex];
        }
    }
}

// devices with subgroup reductions verify against double-precision reference
TEST(OpenCLReductionTest, ShiftSumsMatchDoublePrecisionReferenceOnEveryDevice) {
    PortableReductionOverrideGuard restoreOverride;
    const auto devices = getAvailableDevices();
    ASSERT_FALSE(devices.empty());
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex))) << devices[deviceIndex];
        for (const bool portable : {false, true}) {
            setPortableReductionOverride(portable);
            for (const int order : {3, 5, 7, 9}) {
                const auto program = [&] {
                    switch (order) {
                    case 3: return cl_utils::OpenCLKernelCache<3>::getProgram();
                    case 5: return cl_utils::OpenCLKernelCache<5>::getProgram();
                    case 7: return cl_utils::OpenCLKernelCache<7>::getProgram();
                    default: return cl_utils::OpenCLKernelCache<9>::getProgram();
                    }
                }();
                const int groupSize = cl_utils::workGroupSize(program);
                const int pad = order / 2;
                const int span = 2 * (order - 1) + 1;
                const int numShifts = (span * span + 1) / 2;
                const int numSlots = numShifts + 1;
                const int borderSize = 4 * pad;
                const int shiftSize = numSlots * (1 + 2 * borderSize);
                const int shiftGroups = order >= 9 ? 3 : (order >= 7 ? 2 : 1);
                const int interiorCols = order >= 7 ? 2 : 1;
                auto& manager = OclQueueManager::getInstance();
                for (const auto [width, height] : {
                         std::pair{19, 17},
                         std::pair{67, 65}
                }) {
                    SCOPED_TRACE(std::format("{} p={} {}x{} portable={}", devices[deviceIndex], order, width, height, portable));
                    std::vector<float> input(width * height);
                    uint32_t state = 2026;
                    for (float& value : input) {
                        state = state * 1664525u + 1013904223u;
                        value = static_cast<float>(state >> 8) * (255.0f / 16777216.0f);
                    }
                    const OclArray<float> image(height, width, input.data(), manager.getQueueRaw());
                    // the extra slot holds the sample mean
                    auto shifts = OclArray<uint64_t>::zeros(shiftSize + 1, manager.getQueueRaw());
                    OclArray<float> border(6 * pad * width, manager.getQueueRaw());
                    if (order >= 7) {
                        const auto copy = cl_utils::KernelBuilder(program, "me_copy_border_rows").args(image.clBuffer(), border.clBuffer(), width, height).build();
                        manager.getQueue().enqueueNDRangeKernel(copy, cl::NullRange, cl::NDRange(cl_utils::roundUp(6 * pad * width, groupSize)), cl::NDRange(groupSize));
                    }
                    const int perLine = ((std::max(width, height) + 7) / 8 + groupSize - 1) / groupSize;
                    const int tasks = ((height + 7) / 8) * ((width - 2 * pad + interiorCols - 1) / interiorCols);
                    const int interior = std::max((tasks + groupSize - 1) / groupSize, 1) * shiftGroups;
                    const int borderGroups = perLine * 2 * borderSize * shiftGroups;
                    const size_t available = manager.getDevice().getInfo<CL_DEVICE_LOCAL_MEM_SIZE>();
                    const size_t exactScratch = cl_utils::reductionMode(program) == cl_utils::ReductionMode::Subgroup
                                                    ? cl_utils::reductionScratchBytes(program, "me_shift_sums", cl::NDRange(groupSize), numSlots)
                                                    : static_cast<size_t>(17 * groupSize) * sizeof(float);
                    ASSERT_LE(exactScratch, available);
                    const auto kernel = cl_utils::KernelBuilder(program, "me_shift_sums")
                                            .args(image.clBuffer(), border.clBuffer(), shifts.clBuffer(), width, height, interior, perLine, cl::Local(exactScratch))
                                            .build();
                    manager.getQueue().enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange((interior + borderGroups) * groupSize), cl::NDRange(groupSize));
                    std::vector<uint64_t> actual(shiftSize + 1);
                    shifts.toHost(actual.data());
                    int sampleSum = 0;
                    for (int i = 1; i < 8; i += 2)
                        for (int j = 1; j < 8; j += 2)
                            sampleSum += static_cast<int>(input[((j * width) / 8) * height + (i * height) / 8] + 0.5f);
                    const double center = (sampleSum + 8) / 16;
                    EXPECT_EQ(actual[shiftSize], static_cast<uint64_t>(center));
                    const auto pixel = [&](const int row, const int col) { return static_cast<double>(input[std::clamp(col, 0, width - 1) * height + std::clamp(row, 0, height - 1)]) - center; };
                    const auto borderCoord = [&](const int line, const int size) { return line < 2 * pad ? line - pad : size - 3 * pad + line; };
                    // base the tolerance on absolute values because opposite signs can cancel
                    const auto compare = [&](const int index, const double sum, const double magnitude) {
                        const double value = static_cast<double>(static_cast<int64_t>(actual[index])) / 16384.0;
                        EXPECT_NEAR(value, sum, 0.01 + magnitude * 2.0e-6) << "index=" << index;
                    };
                    const auto lineSums = [&](const int slot, const auto& term) {
                        double sum = 0, magnitude = 0;
                        for (int col = pad; col < width - pad; ++col)
                            for (int row = pad; row < height - pad; ++row) {
                                sum += term(row, col);
                                magnitude += std::abs(term(row, col));
                            }
                        compare(slot, sum, magnitude);
                        for (int line = 0; line < borderSize; ++line) {
                            double rowSum = 0, colSum = 0, rowMagnitude = 0, colMagnitude = 0;
                            const int row = borderCoord(line, height), col = borderCoord(line, width);
                            for (int c = pad; c < width - pad; ++c) {
                                rowSum += term(row, c);
                                rowMagnitude += std::abs(term(row, c));
                            }
                            for (int r = pad; r < height - pad; ++r) {
                                colSum += term(r, col);
                                colMagnitude += std::abs(term(r, col));
                            }
                            compare(numSlots + slot * borderSize + line, rowSum, rowMagnitude);
                            compare(numSlots * (1 + borderSize) + slot * borderSize + line, colSum, colMagnitude);
                        }
                    };
                    int shift = 0;
                    for (int dc = 0; dc < order; ++dc)
                        for (int dr = dc == 0 ? 0 : 1 - order; dr < order; ++dr, ++shift) {
                            SCOPED_TRACE(std::format("shift={}", shift));
                            lineSums(shift, [&](const int row, const int col) { return pixel(row, col) * pixel(row + dr, col + dc); });
                        }
                    SCOPED_TRACE("first order");
                    lineSums(numShifts, pixel);
                }
            }
        }
    }
}
#endif

TEST_F(WatermarkTest, RejectsImagesSmallerThanPredictionWindow) {
    // minimal valid 2x2, 24-bit BMP: 54-byte header + 2 padded rows
    std::array<uint8_t, 70> bmp{};
    bmp[0] = 'B';
    bmp[1] = 'M';
    bmp[2] = 70;
    bmp[10] = 54;
    bmp[14] = 40;
    bmp[18] = 2;
    bmp[22] = 2;
    bmp[26] = 1;
    bmp[28] = 24;
    bmp[34] = 16;
    const fs::path tinyImage = tempDir / "tiny.bmp";
    {
        std::ofstream output(tinyImage, std::ios::binary);
        ASSERT_TRUE(output.write(reinterpret_cast<const char*>(bmp.data()), bmp.size()));
    }
    EXPECT_THROW(loadImage(session.get(), tinyImage.string()), std::invalid_argument);
}

TEST_F(WatermarkTest, OriginalPreviewInterleavesRgbPixelsAndTail) {
    // 3x3 BMP -> one 8 pixel AVX2 block AND 1 scalar pixel (test when it is not multiple of 8)
    std::array<uint8_t, 90> bmp{};
    bmp[0] = 'B';
    bmp[1] = 'M';
    bmp[2] = 90;
    bmp[10] = 54;
    bmp[14] = 40;
    bmp[18] = 3;
    bmp[22] = 3;
    bmp[26] = 1;
    bmp[28] = 24;
    bmp[34] = 36;
    std::vector<uint8_t> expected;
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col) {
            const uint8_t red = static_cast<uint8_t>((row * 3 + col) * 17);
            expected.insert(expected.end(), {red, static_cast<uint8_t>(red + 1), static_cast<uint8_t>(red + 2)});
            const size_t offset = 54 + static_cast<size_t>(2 - row) * 12 + col * 3;
            bmp[offset] = static_cast<uint8_t>(red + 2);
            bmp[offset + 1] = static_cast<uint8_t>(red + 1);
            bmp[offset + 2] = red;
        }
    const fs::path input = tempDir / "preview_tail.bmp";
    {
        std::ofstream output(input, std::ios::binary);
        ASSERT_TRUE(output.write(reinterpret_cast<const char*>(bmp.data()), bmp.size()));
    }
    loadImage(session.get(), input.string(), true);
    const OriginalPixelData preview = takeOriginalPixelData(session.get());
    EXPECT_EQ(preview.width, 3);
    EXPECT_EQ(preview.height, 3);
    EXPECT_EQ(preview.channels, 3);
    EXPECT_EQ(preview.pixels, expected);
}

TEST(ImagePixelsTest, RuntimeAndDirectKernelsMatchScalarAtUnalignedBoundaries) {
    const int originalThreads = omp_get_max_threads();
    struct RestoreThreadCount {
        int count;
        ~RestoreThreadCount() { omp_set_num_threads(count); }
    } restore{originalThreads};
    omp_set_num_threads(1);
    for (size_t count = 0; count <= 257; ++count) {
        SCOPED_TRACE(count);
        std::vector<uint8_t> source(count * 4 + 2), alpha(count + 2);
        for (size_t i = 0; i < source.size(); ++i)
            source[i] = static_cast<uint8_t>((i * 73 + 19) % 256);
        for (size_t i = 0; i < alpha.size(); ++i)
            alpha[i] = std::array<uint8_t, 4>{0, 1, 128, 255}[i % 4];
        for (const int channels : {1, 3, 4}) {
            std::vector<uint8_t> expected(count * channels + 2, 0xa5), actual(expected);
            for (size_t pixel = 0; pixel < count; ++pixel)
                for (int channel = 0; channel < channels; ++channel)
                    expected[1 + pixel * channels + channel] = source[1 + static_cast<size_t>(channel) * count + pixel];
            ImagePixels::makePreview(source.data() + 1, actual.data() + 1, count, channels);
            EXPECT_EQ(actual, expected);
            if (channels != 1) {
                std::fill(actual.begin(), actual.end(), 0xa5);
                ImagePixels::Avx2::interleave(source.data() + 1, actual.data() + 1, count, channels);
                EXPECT_EQ(actual, expected);
                if (ImagePixels::supportsAvx512()) {
                    std::fill(actual.begin(), actual.end(), 0xa5);
                    ImagePixels::Avx512::interleave(source.data() + 1, actual.data() + 1, count, channels);
                    EXPECT_EQ(actual, expected);
                }
            }
        }
        std::vector<uint8_t> expected(source);
        for (size_t pixel = 0; pixel < count; ++pixel)
            for (size_t channel = 0; channel < 3; ++channel)
                if (alpha[1 + pixel] == 0)
                    expected[1 + channel * count + pixel] = 0;
        for (const auto clear : {ImagePixels::clearTransparent, ImagePixels::Avx2::clearTransparent, ImagePixels::supportsAvx512() ? ImagePixels::Avx512::clearTransparent : nullptr}) {
            if (!clear)
                continue;
            std::vector<uint8_t> actual(source);
            clear(actual.data() + 1, alpha.data() + 1, count);
            EXPECT_EQ(actual, expected);
        }
    }
}

TEST_F(WatermarkTest, OriginalPreviewAndTransparentLumaMatchSourceAcrossVectorBoundaries) {
    const auto check = [&](const int width, const int height, const int channels) {
        SCOPED_TRACE(std::format("{}x{} channels={}", width, height, channels));
        const size_t pixelCount = static_cast<size_t>(width) * height;
        std::vector<uint8_t> pixels(pixelCount * channels);
        for (size_t i = 0; i < pixels.size(); ++i)
            pixels[i] = static_cast<uint8_t>((i * 73 + 19) % 256);
        if (channels == 4)
            for (size_t pixel = 0; pixel < pixelCount; ++pixel)
                pixels[pixel * 4 + 3] = std::array<uint8_t, 4>{0, 1, 128, 255}[pixel % 4];
        const fs::path input = tempDir / "original-preview.png";
        png_image png{};
        png.version = PNG_IMAGE_VERSION;
        png.width = width;
        png.height = height;
        png.format = channels == 1 ? PNG_FORMAT_GRAY : channels == 3 ? PNG_FORMAT_RGB : PNG_FORMAT_RGBA;
        ASSERT_TRUE(png_image_write_to_file(&png, input.string().c_str(), 0, pixels.data(), 0, nullptr)) << png.message;
        const auto loaded = InternalUtils::loadImage(input.string(), true);
        EXPECT_EQ(loaded.originalPreview, pixels);
        EXPECT_EQ(loaded.previewChannels, channels);
        std::vector<float> luma(pixelCount);
#if defined(_USE_GPU_)
        loaded.image.toHost(luma.data());
#else
        std::copy_n(loaded.image.getGray().data(), pixelCount, luma.data());
#endif
        for (int row = 0; row < height; ++row)
            for (int col = 0; col < width; ++col) {
                const size_t pixel = static_cast<size_t>(row) * width + col;
                float expected = pixels[pixel * channels];
                if (channels != 1)
                    expected = channels == 4 && pixels[pixel * 4 + 3] == 0
                                   ? 0.0f
                                   : std::fma(static_cast<float>(pixels[pixel * channels + 2]), 0.114f,
                                         std::fma(static_cast<float>(pixels[pixel * channels]), 0.299f, static_cast<float>(pixels[pixel * channels + 1]) * 0.587f));
                ASSERT_NEAR(luma[static_cast<size_t>(col) * height + row], expected, 4e-5f) << "pixel " << pixel;
            }
    };
    for (const int channels : {1, 3, 4}) {
        for (int width = 3; width <= 67; ++width)
            check(width, 3, channels);
        check(1025, 1025, channels);
    }
}

TEST_F(WatermarkTest, EmbedsAndDetects) {
    embedImage(session.get());
    finish();
    prepareDetectionImage(session.get());
    const float correlation = detectEmbeddedBuffer(session.get());
    EXPECT_TRUE(std::isfinite(correlation));
    EXPECT_GT(correlation, 0.5f);
}

TEST_F(WatermarkTest, SavesReloadsAndDetectsFromTemporaryDirectory) {
    embedImage(session.get());
    finish();

    const fs::path requestedPath = tempDir / "result.png";
    const fs::path savedPath = tempDir / "resultW_ME.png";
    saveImage(session.get(), requestedPath.string());
    ASSERT_TRUE(fs::exists(savedPath));

    ImageHandle diskSession = createImageSession(defaultPassword, defaultP, defaultPsnr);
    loadImage(diskSession.get(), savedPath.string());
    const float diskCorrelation = detectLoadedImage(diskSession.get());
    EXPECT_TRUE(std::isfinite(diskCorrelation));
    EXPECT_GT(diskCorrelation, 0.65f);
}

TEST_F(WatermarkTest, WrongPasswordFindsNoWatermark) {
    embedImage(session.get());
    finish();
    const fs::path savedPath = tempDir / "watermarked.png";
    saveImageExact(session.get(), savedPath.string());

    ImageHandle wrongSession = createImageSession("a_different_password", defaultP, defaultPsnr);
    loadImage(wrongSession.get(), savedPath.string());
    const float correlation = detectLoadedImage(wrongSession.get());
    EXPECT_TRUE(std::isfinite(correlation));
    EXPECT_LT(std::abs(correlation), 0.05f);
}

TEST_F(WatermarkTest, FlatImagesStayUnchangedAndCarryNoWatermark) {
    embedImage(session.get());
    EXPECT_TRUE(embedAddedWatermark(session.get()));
    for (const int order : {3, 9}) {
        SCOPED_TRACE(order);
        ImageHandle flat = createImageSession(defaultPassword, order, defaultPsnr);
        loadImage(flat.get(), flatImage.string());
        const SessionPixelData output = embedAndRead(flat.get());
        ASSERT_FALSE(output.pixels.empty());
        EXPECT_TRUE(std::ranges::all_of(output.pixels, [&](const uint8_t value) { return value == output.pixels.front(); }));
        EXPECT_FALSE(embedAddedWatermark(flat.get()));
        const fs::path saved = tempDir / std::format("flat_{}.png", order);
        EXPECT_THROW(saveImageExact(flat.get(), saved.string()), std::runtime_error);
        EXPECT_THROW(saveImage(flat.get(), saved.string()), std::runtime_error);
        EXPECT_TRUE(fs::is_empty(tempDir));
        prepareDetectionImage(flat.get());
        const float correlation = detectEmbeddedBuffer(flat.get());
        EXPECT_TRUE(std::isfinite(correlation));
        EXPECT_LT(std::abs(correlation), 0.01f);
    }
}

TEST_F(WatermarkTest, ReusesSessionAcrossSameSizeRgbAndGrayImages) {
    const SessionPixelData rgb = embedAndRead(session.get());
    ASSERT_EQ(rgb.channels, 3);

    loadImage(session.get(), grayImage.string());
    const SessionPixelData gray = embedAndRead(session.get());
    EXPECT_EQ(gray.width, rgb.width);
    EXPECT_EQ(gray.height, rgb.height);
    EXPECT_EQ(gray.channels, 1);
    EXPECT_EQ(gray.pixels.size(), static_cast<size_t>(gray.width) * gray.height);
}

TEST_F(WatermarkTest, SameInputsAreDeterministicAcrossSessions) {
    const SessionPixelData first = embedAndRead(session.get());

    ImageHandle secondSession = createImageSession(defaultPassword, defaultP, defaultPsnr);
    loadImage(secondSession.get(), colorImage.string());
    const SessionPixelData second = embedAndRead(secondSession.get());
    EXPECT_EQ(first.pixels, second.pixels);
}

TEST_F(WatermarkTest, ExportedImageRemainsStableAcrossSessionReuse) {
    embedImage(session.get());
    finish();
    ExportHandle exported = createReusableExportBuffer();
    exportForSave(session.get(), exported.get());
    const fs::path first = tempDir / "firstW_ME.png";
    const fs::path second = tempDir / "secondW_ME.png";
    const fs::path third = tempDir / "thirdW_ME.png";
    flushToDiskAsync(exported.get(), (tempDir / "first.png").string());

    updateSessionParams(session.get(), defaultP, 30.0f);
    embedImage(session.get());
    finish();
    flushToDiskAsync(exported.get(), (tempDir / "second.png").string());

    std::ifstream firstFile(first, std::ios::binary);
    std::ifstream secondFile(second, std::ios::binary);
    ASSERT_TRUE(firstFile && secondFile);
    const std::vector<char> firstBytes(std::istreambuf_iterator<char>{firstFile}, {});
    const std::vector<char> secondBytes(std::istreambuf_iterator<char>{secondFile}, {});
    EXPECT_EQ(firstBytes, secondBytes);

    exportForSave(session.get(), exported.get());
    flushToDiskAsync(exported.get(), (tempDir / "third.png").string());
    std::ifstream thirdFile(third, std::ios::binary);
    ASSERT_TRUE(thirdFile);
    const std::vector<char> thirdBytes(std::istreambuf_iterator<char>{thirdFile}, {});
    EXPECT_NE(firstBytes, thirdBytes);
}

TEST_F(WatermarkTest, AsyncExactSaveKeepsItsPathAndPixelsAcrossSessionReuse) {
    embedImage(session.get());
    finish();
    const fs::path reference = tempDir / "save_reference.png";
    const fs::path exact = tempDir / "save_exact.png";
    saveImageExact(session.get(), reference.string());
    ImageSaver saver(1);
    saver.saveExact(session.get(), exact.string(), 10);
    loadImage(session.get(), grayImage.string());
    embedImage(session.get());
    saver.save(session.get(), (tempDir / "save_legacy.png").string(), 11);
    const auto results = saver.finish();
    ASSERT_EQ(results.size(), 2u);
    for (const auto& result : results)
        EXPECT_TRUE(result.error.empty()) << result.error;
    ASSERT_TRUE(fs::exists(exact));
    EXPECT_FALSE(fs::exists(tempDir / "save_exactW_ME.png"));
    EXPECT_TRUE(fs::exists(tempDir / "save_legacyW_ME.png"));
    std::ifstream referenceFile(reference, std::ios::binary), exactFile(exact, std::ios::binary);
    const std::vector<char> referenceBytes(std::istreambuf_iterator<char>{referenceFile}, {});
    const std::vector<char> exactBytes(std::istreambuf_iterator<char>{exactFile}, {});
    EXPECT_EQ(referenceBytes, exactBytes);
}

TEST_F(WatermarkTest, DifferentPasswordsProduceDifferentWatermarks) {
    const SessionPixelData first = embedAndRead(session.get());

    ImageHandle secondSession = createImageSession("a_different_password", defaultP, defaultPsnr);
    loadImage(secondSession.get(), colorImage.string());
    const SessionPixelData second = embedAndRead(secondSession.get());
    EXPECT_NE(first.pixels, second.pixels);
}

TEST_F(WatermarkTest, PsnrOnlyUpdatePreservesTheDeterministicWatermark) {
    const SessionPixelData original = embedAndRead(session.get());

    updateSessionParams(session.get(), defaultP, 30.0f);
    const SessionPixelData stronger = embedAndRead(session.get());
    EXPECT_NE(original.pixels, stronger.pixels);

    updateSessionParams(session.get(), defaultP, defaultPsnr);
    const SessionPixelData restored = embedAndRead(session.get());
    EXPECT_EQ(original.pixels, restored.pixels);
}

// a p change keeps the watermark (it depends only on the password and the size): the same output as a new session with that p
TEST_F(WatermarkTest, PredictionOrderUpdateKeepsTheWatermark) {
    const SessionPixelData original = embedAndRead(session.get());

    updateSessionParams(session.get(), 5, defaultPsnr);
    const SessionPixelData updated = embedAndRead(session.get());
    ImageHandle fresh = createImageSession(defaultPassword, 5, defaultPsnr);
    loadImage(fresh.get(), colorImage.string());
    EXPECT_EQ(updated.pixels, embedAndRead(fresh.get()).pixels);

    updateSessionParams(session.get(), defaultP, defaultPsnr);
    EXPECT_EQ(original.pixels, embedAndRead(session.get()).pixels);
}

// a p change creates a new engine, saving before the next embed must not blame the image
TEST_F(WatermarkTest, PredictionOrderUpdateNeedsANewEmbedBeforeSaving) {
    embedImage(session.get());
    const std::string output = (tempDir / "updated.png").string();
    updateSessionParams(session.get(), 5, defaultPsnr);
    EXPECT_THROW(saveImageExact(session.get(), output), std::logic_error);
    EXPECT_FALSE(fs::exists(output));
    embedImage(session.get());
    saveImageExact(session.get(), output);
    EXPECT_TRUE(fs::exists(output));
}

TEST_F(WatermarkTest, SupportsEveryDocumentedPredictionOrder) {
    for (const int predictionOrder : {3, 5, 7, 9}) {
        ImageHandle pSession = createImageSession(defaultPassword, predictionOrder, defaultPsnr);
        loadImage(pSession.get(), colorImage.string());
        const SessionPixelData output = embedAndRead(pSession.get());
        EXPECT_EQ(output.pixels.size(), static_cast<size_t>(output.width) * output.height * output.channels) << "p=" << predictionOrder;
        prepareDetectionImage(pSession.get());
        const float correlation = detectEmbeddedBuffer(pSession.get());
        EXPECT_TRUE(std::isfinite(correlation)) << "p=" << predictionOrder;
        EXPECT_GT(correlation, 0.5f) << "p=" << predictionOrder;
    }
}

TEST_F(WatermarkTest, RejectsUndocumentedPredictionOrder) { EXPECT_THROW(createImageSession(defaultPassword, 4, defaultPsnr), std::invalid_argument); }

// a failed parameter or image update must leave the previous session usable
TEST_F(WatermarkTest, RejectedUpdatesPreserveAWorkingSession) {
    const auto before = embedAndRead(session.get());
    EXPECT_THROW(updateSessionParams(session.get(), 4, defaultPsnr), std::invalid_argument);
    EXPECT_THROW(updateSessionParams(session.get(), 3, std::numeric_limits<float>::infinity()), std::invalid_argument);
    updateSessionParams(session.get(), defaultP, defaultPsnr);
    EXPECT_EQ(embedAndRead(session.get()).pixels, before.pixels);

    const fs::path tiny = tempDir / "tiny.bmp";
    writeNoiseBmp(tiny, 5, 5);
    loadImage(session.get(), tiny.string());
    const auto small = embedAndRead(session.get());
    EXPECT_THROW(updateSessionParams(session.get(), 9, defaultPsnr), std::invalid_argument);
    EXPECT_EQ(embedAndRead(session.get()).pixels, small.pixels);
    writeNoiseBmp(tiny, 2, 2);
    EXPECT_THROW(loadImage(session.get(), tiny.string()), std::invalid_argument);
    EXPECT_EQ(embedAndRead(session.get()).pixels, small.pixels);
}

// output and detection buffers are valid only after their preparation step
TEST_F(WatermarkTest, UnpreparedAndStaleBuffersReportErrors) {
    auto unloaded = createImageSession(defaultPassword, defaultP, defaultPsnr);
    EXPECT_THROW(embedImage(unloaded.get()), std::logic_error);
    EXPECT_THROW(detectLoadedImage(unloaded.get()), std::logic_error);
    EXPECT_THROW(prepareDetectionImage(session.get()), std::logic_error);
    EXPECT_THROW(getSessionPixelData(session.get()), std::logic_error);
    embedImage(session.get());
    EXPECT_THROW(detectEmbeddedBuffer(session.get()), std::logic_error);
    prepareDetectionImage(session.get());
    EXPECT_TRUE(std::isfinite(detectEmbeddedBuffer(session.get())));
    embedImage(session.get());
    EXPECT_THROW(detectEmbeddedBuffer(session.get()), std::logic_error);
    loadImage(session.get(), colorImage.string());
    EXPECT_THROW(getSessionPreviewFormat(session.get()), std::logic_error);
}

// exercise size limits without attempting enormous allocations
TEST(BufferSizeTest, RejectsOverflowBeforeAllocating) {
    using namespace InternalUtils;
    EXPECT_EQ(checkedElements(3840, 2160, 4), 33177600);
    EXPECT_THROW(checkedElements(65536, 65536), std::length_error);
    EXPECT_THROW(checkedElements(32768, 32768, 3), std::length_error);
    EXPECT_THROW(checkedElements(-1, 1), std::invalid_argument);
    EXPECT_THROW(checkedProduct(std::numeric_limits<size_t>::max(), 2), std::length_error);
    EXPECT_THROW(checkedPooledSize(std::numeric_limits<size_t>::max()), std::length_error);
    EXPECT_THROW(checkImageDimensions(std::numeric_limits<unsigned int>::max(), 3), std::invalid_argument);
    EXPECT_NO_THROW(checkVideoPitch(2160, 3840, 4096));
    EXPECT_THROW(checkVideoPitch(2160, 3840, 1 << 30), std::length_error);
    EXPECT_THROW(checkVideoPitch(2160, 3840, -4096), std::invalid_argument);
#if defined(_USE_OPENCL_)
    EXPECT_THROW(OclArray<uint8_t>(65536, 65536, nullptr), std::length_error);
#elif defined(_USE_CUDA_)
    EXPECT_THROW(CudaArray<uint8_t>(65536, 65536, nullptr), std::length_error);
#endif
}

#if defined(_USE_CUDA_)
// a constructor that fails during upload must return its allocation to the pool
TEST(CudaBufferTest, FailedUploadReturnsItsAllocationToThePool) {
    initializeEnvironment(0);
    auto& manager = CudaStreamManager::getInstance();
    const auto stream = manager.getComputeStream();
    for (const int channels : {1, 3}) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        manager.getPool().reset(stream);
        float* allocation = nullptr;
        {
            CudaArray<float> buffer(317, 631, channels, stream);
            allocation = buffer.data();
        }
        if (channels == 1)
            EXPECT_THROW(CudaArray<float>(317, 631, static_cast<const float*>(nullptr), stream), std::runtime_error);
        else
            EXPECT_THROW(CudaArray<float>(317, 631, channels, static_cast<const float*>(nullptr), stream), std::runtime_error);
        // consume intentional runtime error before next test
        cudaGetLastError();
        CudaArray<float> recovered(317, 631, channels, stream);
        EXPECT_EQ(recovered.data(), allocation);
        recovered.fillZero();
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}
#endif

#if defined(_USE_GPU_)
// live handles keep their owning device when another device is selected
TEST_F(WatermarkTest, DeviceSwitchKeepsLiveSessionAndExportOwners) {
    if (getAvailableDevices().size() < 2)
        GTEST_SKIP() << "Requires two GPUs";
    auto preload = preloadImageFromDisk(colorImage.string());
    ASSERT_TRUE(initializeEnvironment(1));
    EXPECT_EQ(getCurrentDeviceIndex(), 1);
    preload.reset();
    EXPECT_EQ(getCurrentDeviceIndex(), 1);
    EXPECT_GT(detectLoadedImage(session.get()) + 1.0f, 0.0f);
    session.reset();
    ASSERT_TRUE(initializeEnvironment(1));
    session = createImageSession(defaultPassword, defaultP, defaultPsnr);
    loadImage(session.get(), colorImage.string());
    embedImage(session.get());
    auto exported = createReusableExportBuffer();
    ASSERT_TRUE(initializeEnvironment(0));
    exportForSave(session.get(), exported.get());
    EXPECT_EQ(getCurrentDeviceIndex(), 0);
    session.reset();
    EXPECT_EQ(getCurrentDeviceIndex(), 0);
    flushToDiskAsync(exported.get(), (tempDir / "old-device.png").string());
    exported.reset();
    ASSERT_TRUE(initializeEnvironment(0));
}
#endif

// for p >= 7 the GPU builds copy 3 * pad rows from the top and 3 * pad rows from the bottom of the image. Below 6 * pad rows the two parts
// overlap, and below 3 * pad rows the copy used to read outside the image (for CUDA: run with compute-sanitizer to check the reads)
TEST_F(WatermarkTest, EmbedsAndDetectsTheSmallestImagesForLargeWindows) {
    for (const int order : {7, 9}) {
        const int pad = order / 2;
        for (int height = order; height < 6 * pad; ++height) {
            for (const int width : {order, order + 3}) {
                const std::string size = std::to_string(width) + "x" + std::to_string(height);
                const fs::path input = tempDir / ("small_" + size + ".bmp");
                writeNoiseBmp(input, width, height);
                ImageHandle small = createImageSession(defaultPassword, order, defaultPsnr);
                loadImage(small.get(), input.string());
                const SessionPixelData output = embedAndRead(small.get());
                EXPECT_EQ(output.width, width) << "p=" << order << " " << size;
                EXPECT_EQ(output.height, height) << "p=" << order << " " << size;
                prepareDetectionImage(small.get());
                const float correlation = detectEmbeddedBuffer(small.get());
                EXPECT_TRUE(std::isfinite(correlation)) << "p=" << order << " " << size;
            }
        }
    }
}

TEST(ParameterValidationTest, RejectsNonFiniteAndNonPositivePsnr) {
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float infinity = std::numeric_limits<float>::infinity();
    for (const float psnr : {nan, infinity, -infinity, 0.0f, -5.0f})
        EXPECT_THROW(createImageSession(defaultPassword, defaultP, psnr), std::invalid_argument) << psnr;
    ImageHandle session = createImageSession(defaultPassword, defaultP, defaultPsnr);
    EXPECT_THROW(updateSessionParams(session.get(), defaultP, nan), std::invalid_argument);
    EXPECT_THROW(updateSessionParams(session.get(), defaultP, infinity), std::invalid_argument);
    EXPECT_NO_THROW(updateSessionParams(session.get(), defaultP, 42.0f));
}

TEST(ParameterValidationTest, RejectsInvalidVideoSettingsBeforeOpeningTheFile) {
    // the file does not exist: invalid settings must fail first (invalid_argument), valid ones then fail to open it (runtime_error)
    VideoSettings settings = makeVideoSettings("missing-video-file.mkv");
    for (const int interval : {0, -1}) {
        settings.watermarkInterval = interval;
        EXPECT_THROW(initVideo(settings), std::invalid_argument) << "interval " << interval;
    }
    settings.watermarkInterval = 1;
    settings.psnr = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(initVideo(settings), std::invalid_argument);
    settings.psnr = 30.0f;
    EXPECT_THROW(initVideo(settings), std::runtime_error);
}

// the Qt UI passes the core UTF-8 paths (QString::toStdString) and builds std::filesystem paths from them, this works only with the
// UTF-8 process code page (utf8.manifest, the test executable has it too). Same steps as the single image and batch workers
TEST_F(WatermarkTest, HandlesNonAsciiPathsLikeTheUi) {
    const auto utf8 = [](const fs::path& path) {
        const std::u8string text = path.u8string();
        return std::string(text.begin(), text.end());
    };
    const fs::path folder = tempDir / u8"\u0392\u03af\u03bd\u03c4\u03b5\u03bf \u03b4\u03bf\u03ba\u03b9\u03bc\u03ae";
    fs::create_directories(folder);
    fs::copy_file(colorImage, folder / u8"\u03b5\u03b9\u03ba\u03cc\u03bd\u03b1.png");
    fs::copy_file(grayImage, folder / u8"\u03b3\u03ba\u03c1\u03af\u03b6\u03b1.jpg");

    // single image: load, embed and save through UTF-8 strings
    ImageHandle single = createImageSession(defaultPassword, defaultP, defaultPsnr);
    loadImage(single.get(), utf8(folder / u8"\u03b5\u03b9\u03ba\u03cc\u03bd\u03b1.png"), true);
    embedImage(single.get());
    finish();
    const fs::path saved = folder / u8"\u03b1\u03c0\u03bf\u03c4\u03ad\u03bb\u03b5\u03c3\u03bc\u03b1.png";
    saveImageExact(single.get(), utf8(saved));
    EXPECT_TRUE(fs::exists(saved));

    // batch: the folder comes back from its UTF-8 text, then list, preload, embed and save
    const fs::path batchFolder(utf8(folder));
    ASSERT_TRUE(fs::is_directory(batchFolder));
    const std::vector<fs::path> files = WatermarkCore::getValidImageFiles(batchFolder);
    ASSERT_EQ(files.size(), 3u);
    const fs::path outputDir = batchFolder / "watermark_output";
    fs::create_directories(outputDir);
    ImageHandle batch = createImageSession(defaultPassword, defaultP, defaultPsnr);
    ExportHandle exportBuffer = createReusableExportBuffer();
    for (const fs::path& file : files) {
        bindPreloadedImage(batch.get(), preloadImageFromDisk(file.string()));
        embedImage(batch.get());
        exportForSave(batch.get(), exportBuffer.get());
        flushToDiskAsync(exportBuffer.get(), (outputDir / file.filename()).string());
    }
    EXPECT_EQ(std::distance(fs::directory_iterator(outputDir), fs::directory_iterator{}), 3);
}

TEST_F(WatermarkTest, PreservesTheAlphaChannelWhenSaving) {
    ASSERT_TRUE(fs::exists(alphaImage)) << alphaImage;
    ImageHandle alphaSession = createImageSession(defaultPassword, defaultP, defaultPsnr);
    loadImage(alphaSession.get(), alphaImage.string(), true);
    const OriginalPixelData original = takeOriginalPixelData(alphaSession.get());
    ASSERT_EQ(original.channels, 4);
    embedImage(alphaSession.get());
    finish();

    const fs::path requested = tempDir / "alpha.png";
    const fs::path saved = tempDir / "alphaW_ME.png";
    saveImage(alphaSession.get(), requested.string());
    ASSERT_TRUE(fs::exists(saved));

    ExportHandle exported = createReusableExportBuffer();
    exportForSave(alphaSession.get(), exported.get());
    const fs::path exportedSaved = tempDir / "alpha_exportW_ME.png";
    auto saveTask = std::async(std::launch::async, flushToDiskAsync, exported.get(), (tempDir / "alpha_export.png").string());
    loadImage(alphaSession.get(), colorImage.string());
    saveTask.get();
    ASSERT_TRUE(fs::exists(exportedSaved));

    for (const fs::path& output : {saved, exportedSaved}) {
        // reloading must preserve every alpha byte and keep the watermark detectable
        ImageHandle reloaded = createImageSession(defaultPassword, defaultP, defaultPsnr);
        loadImage(reloaded.get(), output.string(), true);
        const OriginalPixelData result = takeOriginalPixelData(reloaded.get());
        ASSERT_EQ(result.width, original.width);
        ASSERT_EQ(result.height, original.height);
        ASSERT_EQ(result.channels, 4);
        ASSERT_EQ(result.pixels.size(), original.pixels.size());
        for (size_t offset = 3; offset < original.pixels.size(); offset += 4) {
            if (result.pixels[offset] != original.pixels[offset]) {
                ADD_FAILURE() << output << " differs in alpha at pixel " << offset / 4;
                break;
            }
        }
        const float correlation = detectLoadedImage(reloaded.get());
        EXPECT_TRUE(std::isfinite(correlation));
        EXPECT_GT(correlation, 0.5f);
    }
}

#if defined(_USE_EIGEN_)
TEST(EigenPredictionTest, VectorRemaindersMatchClampedReferenceCalculations) {
    const int originalThreads = omp_get_max_threads();
    struct RestoreThreadCount {
        int count;
        ~RestoreThreadCount() { omp_set_num_threads(count); }
    } restore{originalThreads};
    omp_set_num_threads(1);

    const auto check = []<int p> {
        constexpr int pad = p / 2;
        constexpr int neighbors = (p * p) - 1;
        constexpr int width = 29;
        for (int height = p; height < p + 32; ++height) {
            SCOPED_TRACE(std::format("p={} {}x{}", p, width, height));
            Eigen::ArrayXXf image(height, width), watermark(height, width);
            uint32_t state = 0x3456789a;
            // integer pixels keep these products and column sums exact in float
            for (int i = 0; i < image.size(); ++i) {
                state = (state * 1664525u) + 1013904223u;
                image(i) = static_cast<float>(32 + ((state >> 24) % 192));
                watermark(i) = static_cast<float>((state >> 8) & 255) / 128.0f - 1.0f;
            }
            PredictionErrorMatrixData<p> prediction(height, width);
            ASSERT_TRUE(prediction.computeCoefficients(image.data()));
            Eigen::Matrix<double, neighbors, neighbors> expectedRx = Eigen::Matrix<double, neighbors, neighbors>::Zero();
            Eigen::Matrix<double, neighbors, 1> expectedRxCenter = Eigen::Matrix<double, neighbors, 1>::Zero();
            for (int col = 0; col < width; ++col) {
                for (int row = 0; row < height; ++row) {
                    Eigen::Matrix<double, neighbors, 1> values;
                    int k = 0;
                    for (int dc = -pad; dc <= pad; ++dc)
                        for (int dr = -pad; dr <= pad; ++dr)
                            if (dc != 0 || dr != 0)
                                values(k++) = image(std::clamp(row + dr, 0, height - 1), std::clamp(col + dc, 0, width - 1));
                    expectedRx.noalias() += values * values.transpose();
                    expectedRxCenter.noalias() += values * image(row, col);
                }
            }
            EXPECT_EQ((prediction.Rx - expectedRx).cwiseAbs().maxCoeff(), 0.0);
            EXPECT_EQ((prediction.rx - expectedRxCenter).cwiseAbs().maxCoeff(), 0.0);
            const auto errorOf = [&](const Eigen::ArrayXXd& values) {
                Eigen::ArrayXXd error(height, width);
                for (int col = 0; col < width; ++col) {
                    for (int row = 0; row < height; ++row) {
                        double value = values(row, col);
                        int k = 0;
                        for (int dc = -pad; dc <= pad; ++dc)
                            for (int dr = -pad; dr <= pad; ++dr)
                                if (dc != 0 || dr != 0)
                                    value -= prediction.coefficients(k++) * values(std::clamp(row + dr, 0, height - 1), std::clamp(col + dc, 0, width - 1));
                        error(row, col) = value;
                    }
                }
                return error;
            };
            const Eigen::ArrayXXd error = errorOf(image.cast<double>());
            const Eigen::ArrayXXd masked = error.abs() * watermark.cast<double>();
            const Eigen::ArrayXXd maskedError = errorOf(masked);
            const double expectedCorrelation = (error * maskedError).sum() / std::sqrt(error.square().sum() * maskedError.square().sum());
            auto halfWatermark = std::make_unique_for_overwrite<uint16_t[]>(watermark.size());
            for (Eigen::Index i = 0; i < watermark.size(); ++i)
                halfWatermark[i] = HalfFloat::fromFloat(watermark(i));
            WatermarkEigen<p> object(height, width, std::move(halfWatermark), defaultPsnr);
            ImageBuffer input{Eigen::ArrayXXf(image)};
            EXPECT_NEAR(object.detectWatermark(input), expectedCorrelation, 2e-5);
            ImageOutputBuffer output;
            object.makeWatermark(input, output, WatermarkBase::Layout::ColMajor);
            const double strength = 255.0 / std::sqrt(std::pow(10.0, defaultPsnr / 10.0) * masked.square().mean());
            int maxPixelDifference = 0;
            for (int i = 0; i < image.size(); ++i) {
                const int expected = static_cast<int>(std::clamp(std::floor(image(i) + (strength * masked(i)) + 0.5), 0.0, 255.0));
                maxPixelDifference = std::max(maxPixelDifference, std::abs(static_cast<int>(output.getGray()(i)) - expected));
            }
            EXPECT_LE(maxPixelDifference, 1);
        }
    };
    check.operator()<3>();
    check.operator()<5>();
    check.operator()<7>();
    check.operator()<9>();
}

TEST(EigenDetectionTest, LargePredictionWindowsRemainStableWithOneThread) {
    initializeEnvironment(0);
    const int originalThreads = omp_get_max_threads();
    struct RestoreThreadCount {
        int count;
        ~RestoreThreadCount() { omp_set_num_threads(count); }
    } restore{originalThreads};

    const auto correlationAt = [](const int threads, const int order) {
        omp_set_num_threads(threads);
        auto image = createImageSession(defaultPassword, order, defaultPsnr);
        loadImage(image.get(), "samples/images/4k.png");
        embedImage(image.get());
        prepareDetectionImage(image.get());
        return detectEmbeddedBuffer(image.get());
    };

    for (const int order : {7, 9}) {
        const float singleThread = correlationAt(1, order);
        EXPECT_TRUE(std::isfinite(singleThread)) << "p=" << order;
        EXPECT_GT(singleThread, 0.75f) << "p=" << order;
        if (originalThreads > 1) {
            const float parallel = correlationAt(std::min(originalThreads, 16), order);
            EXPECT_NEAR(singleThread, parallel, 0.01f) << "p=" << order;
        }
    }
}

#endif

#if defined(_USE_GPU_)
TEST(GpuDetectionTest, FourKLargePredictionWindowsRemainDetectable) {
    const auto devices = getAvailableDevices();
    ASSERT_FALSE(devices.empty());
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex))) << devices[deviceIndex];
        for (const int order : {7, 9}) {
            auto image = createImageSession(defaultPassword, order, defaultPsnr);
            loadImage(image.get(), "samples/images/4k.png");
            embedImage(image.get());
            prepareDetectionImage(image.get());
            const float correlation = detectEmbeddedBuffer(image.get());
            EXPECT_TRUE(std::isfinite(correlation)) << devices[deviceIndex] << " p=" << order;
            EXPECT_GT(correlation, 0.75f) << devices[deviceIndex] << " p=" << order;
        }
    }
}

// correlations of the two kernel detection that the detection kernel replaced, images smaller than a tile, partial tiles, exact tiles and heights that are not a multiple of 4
TEST_F(WatermarkTest, GpuDetectionMatchesTheRecordedCorrelationsOnEveryDevice) {
    struct Recorded {
        int width, height, order;
        float plain, embedded;
    };
    static constexpr Recorded recorded[] = {
        {9,   9,   3, +0.2024214f, +0.2739380f},
        {9,   9,   5, +0.3126046f, +0.3606846f},
        {9,   9,   7, +0.3091328f, +0.3835911f},
        {9,   9,   9, +0.1513597f, +0.0974887f},
        {17,  31,  3, -0.0150238f, +0.0928999f},
        {17,  31,  5, +0.0001131f, +0.1042330f},
        {17,  31,  7, +0.0298941f, +0.1315140f},
        {17,  31,  9, -0.0376275f, +0.0693105f},
        {24,  128, 3, +0.0116431f, +0.1155904f},
        {24,  128, 5, +0.0144428f, +0.1160471f},
        {24,  128, 7, +0.0140579f, +0.1157609f},
        {24,  128, 9, +0.0112545f, +0.1127171f},
        {25,  129, 3, -0.0249119f, +0.0786041f},
        {25,  129, 5, -0.0158550f, +0.0864549f},
        {25,  129, 7, -0.0230039f, +0.0785141f},
        {25,  129, 9, -0.0246187f, +0.0767896f},
        {47,  255, 3, +0.0196201f, +0.1213135f},
        {47,  255, 5, +0.0192539f, +0.1194073f},
        {47,  255, 7, +0.0150896f, +0.1149511f},
        {47,  255, 9, +0.0152225f, +0.1149156f},
        {130, 100, 3, +0.0121053f, +0.1134467f},
        {130, 100, 5, +0.0057079f, +0.1066940f},
        {130, 100, 7, +0.0101088f, +0.1103182f},
        {130, 100, 9, +0.0129810f, +0.1126300f},
        {333, 217, 3, -0.0005381f, +0.1016815f},
        {333, 217, 5, +0.0061207f, +0.1068454f},
        {333, 217, 7, +0.0052076f, +0.1054177f},
        {333, 217, 9, +0.0047961f, +0.1048735f},
        {641, 479, 3, +0.0040120f, +0.1057981f},
        {641, 479, 5, +0.0025408f, +0.1029993f},
        {641, 479, 7, +0.0034656f, +0.1033886f},
        {641, 479, 9, +0.0034434f, +0.1032163f},
    };
    for (const Recorded& r : recorded) {
        const fs::path input = tempDir / std::format("noise_{}x{}.bmp", r.width, r.height);
        if (!fs::exists(input))
            writeNoiseBmp(input, r.width, r.height);
    }
    const auto devices = getAvailableDevices();
    ASSERT_FALSE(devices.empty());
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex))) << devices[deviceIndex];
        for (const Recorded& r : recorded) {
            SCOPED_TRACE(std::format("{} p={} {}x{}", devices[deviceIndex], r.order, r.width, r.height));
            ImageHandle image = createImageSession(defaultPassword, r.order, defaultPsnr);
            loadImage(image.get(), (tempDir / std::format("noise_{}x{}.bmp", r.width, r.height)).string());
            EXPECT_NEAR(detectLoadedImage(image.get()), r.plain, 1.0e-5f);
            embedImage(image.get());
            prepareDetectionImage(image.get());
            EXPECT_NEAR(detectEmbeddedBuffer(image.get()), r.embedded, 1.0e-5f);
        }
    }
}

// rounding can hide the difference between 250 and 251 from the solver
TEST_F(WatermarkTest, GpuEmbedsBrightLowContrastImagesOnEveryDevice) {
    constexpr int width = 1920, height = 1080;
    const fs::path input = tempDir / "bright_low_contrast.pgm";
    {
        std::vector<char> pixels(static_cast<size_t>(width) * height);
        uint32_t state = 7;
        for (char& pixel : pixels) {
            state = (state * 1664525u) + 1013904223u;
            pixel = static_cast<char>(250 + (state >> 31));
        }
        std::ofstream output(input, std::ios::binary);
        output << "P5\n" << width << ' ' << height << "\n255\n";
        ASSERT_TRUE(output.write(pixels.data(), static_cast<std::streamsize>(pixels.size())));
    }
    const auto devices = getAvailableDevices();
    ASSERT_FALSE(devices.empty());
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex))) << devices[deviceIndex];
        for (const int p : {7, 9}) {
            SCOPED_TRACE(std::format("{} p={}", devices[deviceIndex], p));
            ImageHandle image = createImageSession(defaultPassword, p, 40.0f);
            loadImage(image.get(), input.string());
            embedImage(image.get());
            EXPECT_TRUE(embedAddedWatermark(image.get()));
            prepareDetectionImage(image.get());
            EXPECT_GT(detectEmbeddedBuffer(image.get()), 0.8f);
        }
    }
}
#endif

// the display buffer is the planar session output interleaved, for sizes with partial GPU tiles and SIMD blocks, the row padding stays untouched
TEST_F(WatermarkTest, PreviewMatchesTheSessionPixelsWithPaddedRows) {
    // the fixture session belongs to device 0, every device gets its own session
    session.reset();
    const auto check = [&](const std::string& device) {
        ImageHandle previewSession = createImageSession(defaultPassword, defaultP, defaultPsnr);
        for (const auto [width, height] : {
                 std::pair{9,  9 },
                 std::pair{13, 11},
                 std::pair{16, 31},
                 std::pair{33, 35},
                 std::pair{70, 47}
        }) {
            for (const int channels : {1, 3}) {
                const std::string name = std::format("{} preview_{}x{}_{}", device, width, height, channels);
                const fs::path input = tempDir / std::format("preview_{}x{}{}", width, height, channels == 3 ? ".bmp" : ".pgm");
                if (channels == 3)
                    writeNoiseBmp(input, width, height);
                else
                    writeNoisePgm(input, width, height);
                loadImage(previewSession.get(), input.string());
                const SessionPixelData source = embedAndRead(previewSession.get());
                ASSERT_EQ(source.channels, channels) << name;
                const PreviewFormat format = getSessionPreviewFormat(previewSession.get());
                EXPECT_EQ(format.width, width) << name;
                EXPECT_EQ(format.height, height) << name;
                EXPECT_EQ(format.channels, channels) << name;

                const size_t stride = static_cast<size_t>(width) * channels + 3;
                const size_t planeSize = static_cast<size_t>(width) * height;
                std::vector<uint8_t> preview(stride * height, 0xA5);
                copySessionPreview(previewSession.get(), preview.data(), stride);
                int mismatches = 0;
                for (int row = 0; row < height; ++row) {
                    for (int col = 0; col < width; ++col)
                        for (int channel = 0; channel < channels; ++channel)
                            mismatches += preview[static_cast<size_t>(row) * stride + col * channels + channel] !=
                                          source.pixels[static_cast<size_t>(channel) * planeSize + static_cast<size_t>(col) * height + row];
                    for (size_t padding = static_cast<size_t>(width) * channels; padding < stride; ++padding)
                        mismatches += preview[static_cast<size_t>(row) * stride + padding] != 0xA5;
                }
                EXPECT_EQ(mismatches, 0) << name;
            }
        }
    };
#if defined(_USE_CUDA_) || defined(_USE_OPENCL_)
    forEachDevice(check);
#else
    check(getDeviceName());
#endif
}

// RGBA previews must match saved pixels while leaving row padding untouched
TEST_F(WatermarkTest, RgbaPreviewMatchesSavedPixelsAndPreservesPadding) {
    constexpr int width = 23, height = 17;
    std::vector<uint8_t> input(width * height * 4);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<uint8_t>((i * 73 + 19) % 256);
    for (size_t i = 3; i < input.size(); i += 4)
        input[i] = std::array<uint8_t, 3>{0, 128, 255}[(i / 4) % 3];
    const auto path = tempDir / "rgba.png";
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = width;
    image.height = height;
    image.format = PNG_FORMAT_RGBA;
    ASSERT_TRUE(png_image_write_to_file(&image, path.string().c_str(), 0, input.data(), 0, nullptr));
    loadImage(session.get(), path.string());
    const auto planar = embedAndRead(session.get());
    ASSERT_EQ(getSessionPreviewFormat(session.get()).channels, 4);
    constexpr size_t stride = width * 4 + 7;
    std::vector<uint8_t> preview(stride * height, 0xA5);
    copySessionPreview(session.get(), preview.data(), stride);
    const auto saved = tempDir / "saved-rgba.png";
    saveImageExact(session.get(), saved.string());
    png_image decoded{};
    decoded.version = PNG_IMAGE_VERSION;
    ASSERT_TRUE(png_image_begin_read_from_file(&decoded, saved.string().c_str()));
    decoded.format = PNG_FORMAT_RGBA;
    std::vector<uint8_t> savedPixels(PNG_IMAGE_SIZE(decoded));
    ASSERT_TRUE(png_image_finish_read(&decoded, nullptr, savedPixels.data(), 0, nullptr));
    png_image_free(&decoded);
    int mismatches = 0;
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            const size_t pixel = static_cast<size_t>(row) * width + col;
            for (int channel = 0; channel < 4; ++channel) {
                const uint8_t actual = preview[row * stride + col * 4 + channel];
                mismatches += actual != savedPixels[pixel * 4 + channel];
                mismatches += actual != (channel == 3 ? input[pixel * 4 + 3] : planar.pixels[channel * width * height + col * height + row]);
            }
        }
        for (size_t padding = width * 4; padding < stride; ++padding)
            mismatches += preview[row * stride + padding] != 0xA5;
    }
    EXPECT_EQ(mismatches, 0);
}

// EXIF orientations load upright, matching orientation 1 pixels and preview
// the image is 8x8 blocks of one color, exact in a quality 100 4:4:4 JPEG
TEST_F(WatermarkTest, ExifOrientationsLoadUpright) {
    // the fixture session belongs to device 0, every device gets its own sessions
    session.reset();
    constexpr int width = 40;
    constexpr int height = 72;
    const auto check = [&](const std::string& device) {
        for (const int channels : {1, 3}) {
            std::vector<uint8_t> blockColors(static_cast<size_t>(width / 8) * (height / 8) * channels);
            uint32_t state = 777;
            for (uint8_t& color : blockColors) {
                state = (state * 1664525u) + 1013904223u;
                color = static_cast<uint8_t>(state >> 24);
            }
            std::vector<uint8_t> displayed(static_cast<size_t>(width) * height * channels);
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x)
                    for (int channel = 0; channel < channels; ++channel)
                        displayed[(static_cast<size_t>(y) * width + x) * channels + channel] = blockColors[((y / 8) * (width / 8) + (x / 8)) * channels + channel];

            SessionPixelData reference;
            OriginalPixelData referenceOriginal;
            for (int orientation = 1; orientation <= 8; ++orientation) {
                const std::string name = std::format("{} channels={} orientation={}", device, channels, orientation);
                const fs::path input = tempDir / std::format("oriented_{}_{}.jpg", channels, orientation);
                writeOrientedJpeg(input, displayed, width, height, channels, orientation);
                ImageHandle oriented = createImageSession(defaultPassword, defaultP, defaultPsnr);
                loadImage(oriented.get(), input.string(), true);
                OriginalPixelData original = takeOriginalPixelData(oriented.get());
                const SessionPixelData output = embedAndRead(oriented.get());
                ASSERT_EQ(output.width, width) << name;
                ASSERT_EQ(output.height, height) << name;
                ASSERT_EQ(output.channels, channels) << name;
                ASSERT_EQ(original.width, width) << name;
                ASSERT_EQ(original.height, height) << name;
                ASSERT_EQ(original.channels, channels) << name;
                if (orientation == 1) {
                    // gray blocks survive the JPEG exactly (color blocks go through YCbCr)
                    if (channels == 1)
                        EXPECT_TRUE(original.pixels == displayed) << name;
                    reference = output;
                    referenceOriginal = std::move(original);
                    continue;
                }
                EXPECT_TRUE(output.pixels == reference.pixels) << name;
                EXPECT_TRUE(original.pixels == referenceOriginal.pixels) << name;
            }
        }
    };
#if defined(_USE_CUDA_) || defined(_USE_OPENCL_)
    forEachDevice(check);
#else
    check(getDeviceName());
#endif
}

// the EXIF sample loads upright (1280x720), close to 720p.png (it is a quality 95 JPEG of it)
TEST_F(WatermarkTest, ExifSampleLoadsUpright) {
    ImageHandle rotated = createImageSession(defaultPassword, defaultP, defaultPsnr);
    loadImage(rotated.get(), exifImage.string(), true);
    loadImage(session.get(), "samples/images/720p.png", true);
    EXPECT_EQ(getImageDims(rotated.get()), std::make_pair(720, 1280));
    const OriginalPixelData shown = takeOriginalPixelData(rotated.get());
    const OriginalPixelData expected = takeOriginalPixelData(session.get());
    ASSERT_EQ(shown.width, 1280);
    ASSERT_EQ(shown.height, 720);
    ASSERT_EQ(shown.channels, expected.channels);
    ASSERT_EQ(shown.pixels.size(), expected.pixels.size());
    double difference = 0.0;
    for (size_t i = 0; i < shown.pixels.size(); ++i)
        difference += std::abs(static_cast<int>(shown.pixels[i]) - static_cast<int>(expected.pixels[i]));
    EXPECT_LT(difference / static_cast<double>(shown.pixels.size()), 2.0);
}

// images greater than 8 bits per sample are rejected (the 8-bit loaders would truncate them)
TEST_F(WatermarkTest, RejectsHighBitDepthImages) {
    constexpr int width = 24;
    constexpr int height = 16;
    const auto writePng = [&](const fs::path& path, const uint32_t format, const void* pixels, const void* colormap, const uint32_t colormapEntries) {
        png_image image{};
        image.version = PNG_IMAGE_VERSION;
        image.width = width;
        image.height = height;
        image.format = format;
        image.colormap_entries = colormapEntries;
        ASSERT_NE(png_image_write_to_file(&image, path.string().c_str(), 0, pixels, 0, colormap), 0) << image.message;
    };
    const std::vector<uint16_t> deep(static_cast<size_t>(width) * height * 3, 40000);
    const fs::path deepRgb = tempDir / "deep_rgb.png";
    const fs::path deepGray = tempDir / "deep_gray.png";
    writePng(deepRgb, PNG_FORMAT_LINEAR_RGB, deep.data(), nullptr, 0);
    writePng(deepGray, PNG_FORMAT_LINEAR_Y, deep.data(), nullptr, 0);
    EXPECT_THROW(loadImage(session.get(), deepRgb.string()), std::runtime_error);
    EXPECT_THROW(loadImage(session.get(), deepGray.string()), std::runtime_error);

    // 4 colors: a 2-bit palette PNG, loaded as 8-bit RGB
    constexpr std::array<uint8_t, 12> palette{10, 200, 30, 250, 5, 90, 0, 0, 0, 255, 255, 255};
    std::vector<uint8_t> indices(static_cast<size_t>(width) * height);
    for (size_t i = 0; i < indices.size(); ++i)
        indices[i] = static_cast<uint8_t>((i * 7 + i / width) % 4);
    const fs::path palettePng = tempDir / "palette.png";
    writePng(palettePng, PNG_FORMAT_RGB_COLORMAP, indices.data(), palette.data(), 4);
    loadImage(session.get(), palettePng.string(), true);
    const OriginalPixelData original = takeOriginalPixelData(session.get());
    ASSERT_EQ(original.channels, 3);
    std::vector<uint8_t> expected;
    for (const uint8_t index : indices)
        expected.insert(expected.end(), palette.begin() + index * 3, palette.begin() + index * 3 + 3);
    EXPECT_TRUE(original.pixels == expected);
}

// JPEG decoding matches libjpeg reference within +-3 rounding tolerance
// the odd size has partial chroma blocks
TEST_F(WatermarkTest, LoadsJpegVariantsLikeLibjpeg) {
#if defined(_USE_CUDA_)
    constexpr int tolerance = 3;
#else
    constexpr int tolerance = 0;
#endif
    struct Variant {
        const char* name;
        int components;
        int sampling;
        bool progressive;
    };
    constexpr Variant variants[] = {
        {"420",              3, 2, false},
        {"444",              3, 1, false},
        {"gray",             1, 1, false},
        {"progressive_420",  3, 2, true },
        {"progressive_gray", 1, 1, true }
    };
    for (const auto [width, height] : {
             std::pair{101, 77},
             std::pair{128, 64}
    }) {
        for (const Variant& variant : variants) {
            const std::string name = std::format("{}_{}x{}", variant.name, width, height);
            const fs::path path = tempDir / (name + ".jpg");
            writeJpeg(path, jpegTestPattern(width, height, variant.components), width, height, variant.components, variant.sampling, variant.progressive);
            const DecodedJpeg expected = decodeJpeg(path);
#if defined(_USE_CUDA_)
            EXPECT_TRUE(decodesWithNvJpeg(path)) << name;
#endif
            ImageHandle jpegSession = createImageSession(defaultPassword, defaultP, defaultPsnr);
            loadImage(jpegSession.get(), path.string(), true);
            const OriginalPixelData original = takeOriginalPixelData(jpegSession.get());
            ASSERT_EQ(original.width, width) << name;
            ASSERT_EQ(original.height, height) << name;
            ASSERT_EQ(original.channels, variant.components) << name;
            ASSERT_EQ(original.pixels.size(), expected.pixels.size()) << name;
            int maxDifference = 0;
            for (size_t i = 0; i < original.pixels.size(); ++i)
                maxDifference = std::max(maxDifference, std::abs(static_cast<int>(original.pixels[i]) - static_cast<int>(expected.pixels[i])));
            EXPECT_LE(maxDifference, tolerance) << name;
        }
    }
}

// JPEG has no alpha channel: 4 component (CMYK) JPEG is rejected instead of taking K as the alpha
// nvJPEG treats every color JPEG as YCbCr, files with RGB components must go to libjpeg
TEST_F(WatermarkTest, LoadsJpegsWithRgbComponents) {
    constexpr int width = 97, height = 65;
    const std::vector<uint8_t> pixels = jpegTestPattern(width, height, 3);
    const auto detected = [](const fs::path& path) {
        const std::vector<uint8_t> file = readBytes(path);
        return ImageDecoders::jpegStoresRgb(file.data(), file.size());
    };
    const fs::path standard = tempDir / "ycbcr.jpg";
    writeJpeg(standard, pixels, width, height, 3, 2, false);
    EXPECT_FALSE(detected(standard));
    for (const bool adobeMarker : {true, false}) {
        SCOPED_TRACE(adobeMarker ? "Adobe marker" : "component names");
        std::vector<uint8_t> jpeg(pixels.size() * 2 + 65536);
        unsigned char* buffer = jpeg.data();
        unsigned long size = static_cast<unsigned long>(jpeg.size());
        jpeg_compress_struct compressor{};
        jpeg_error_mgr errors{};
        compressor.err = jpeg_std_error(&errors);
        jpeg_create_compress(&compressor);
        jpeg_mem_dest(&compressor, &buffer, &size);
        compressor.image_width = width;
        compressor.image_height = height;
        compressor.input_components = 3;
        compressor.in_color_space = JCS_RGB;
        jpeg_set_defaults(&compressor);
        jpeg_set_colorspace(&compressor, JCS_RGB);
        jpeg_set_quality(&compressor, 95, TRUE);
        compressor.write_Adobe_marker = adobeMarker ? TRUE : FALSE;
        jpeg_start_compress(&compressor, TRUE);
        for (int row = 0; row < height; ++row) {
            JSAMPROW rowPointer = const_cast<uint8_t*>(pixels.data()) + static_cast<size_t>(row) * width * 3;
            jpeg_write_scanlines(&compressor, &rowPointer, 1);
        }
        jpeg_finish_compress(&compressor);
        jpeg_destroy_compress(&compressor);
        ASSERT_EQ(buffer, jpeg.data());
        jpeg.resize(size);
        const fs::path path = tempDir / std::format("rgb_{}.jpg", adobeMarker);
        writeBytes(path, jpeg);
        EXPECT_TRUE(detected(path));
        // a cut header must not read past the end
        for (size_t cut = 0; cut < 200; ++cut) {
            const std::vector<uint8_t> partial(jpeg.begin(), jpeg.begin() + static_cast<ptrdiff_t>(cut));
            ImageDecoders::jpegStoresRgb(partial.data(), partial.size());
        }
        const DecodedJpeg reference = decodeJpeg(path);
        expectLoads(path, reference.pixels, width, height);
        int64_t error = 0;
        for (size_t i = 0; i < pixels.size(); ++i)
            error += std::abs(reference.pixels[i] - pixels[i]);
        EXPECT_LT(static_cast<double>(error) / pixels.size(), 4.0);
    }
}

// CImg reads short palettes as black and always assumes 5-5-5 for 16-bit pixels
TEST_F(WatermarkTest, LoadsBmpPalettesAndBitMasks) {
    constexpr int width = 67, height = 41;
    const auto index = [](const int x, const int y, const int colors) { return ((x * 5) + (y * 3) + (x * y / 7)) % colors; };
    const auto expected = [&](const auto& color) {
        std::vector<uint8_t> pixels;
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                for (const int value : color(x, y))
                    pixels.push_back(static_cast<uint8_t>(value));
        return pixels;
    };
    const auto paletteColor = [](const int entry) { return std::array<int, 3>{(entry * 37 + 11) & 255, (entry * 91 + 5) & 255, (entry * 53 + 200) & 255}; };
    const auto palette = [&](const int colors) {
        std::vector<uint8_t> bytes;
        for (int entry = 0; entry < colors; ++entry) {
            const auto [red, green, blue] = paletteColor(entry);
            append(bytes, {static_cast<uint8_t>(blue), static_cast<uint8_t>(green), static_cast<uint8_t>(red), 0});
        }
        return bytes;
    };
    for (const auto& [bits, colors] : {
             std::pair{1, 2  },
             {4, 11 },
             {8, 200},
             {8, 256}
    }) {
        const size_t rowBytes = ((static_cast<size_t>(width) * bits + 31) / 32) * 4;
        std::vector<uint8_t> rows(rowBytes * height);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                rows[(height - 1 - y) * rowBytes + (x * bits / 8)] |= static_cast<uint8_t>(index(x, y, colors) << (8 - bits - (x * bits % 8)));
        const fs::path path = tempDir / std::format("palette_{}_{}.bmp", bits, colors);
        writeBytes(path, bmpFile(width, height, bits, 0, colors, palette(colors), rows));
        expectLoads(path, expected([&](const int x, const int y) { return paletteColor(index(x, y, colors)); }), width, height);
    }

    struct Layout {
        const char* name;
        std::array<int, 3> shift;
        std::array<int, 3> highest;
        bool masks;
    };
    for (const Layout& layout : {
             Layout{"565", {11, 5, 0}, {31, 63, 31}, true },
             Layout{"555", {10, 5, 0}, {31, 31, 31}, false}
    }) {
        const auto field = [&](const int x, const int y, const int channel) { return index(x + (channel * 9), y + channel, layout.highest[channel] + 1); };
        const size_t rowBytes = ((static_cast<size_t>(width) * 16 + 31) / 32) * 4;
        std::vector<uint8_t> rows;
        // negative heights store the top row first
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x)
                append16(rows, static_cast<uint32_t>((field(x, y, 0) << layout.shift[0]) | (field(x, y, 1) << layout.shift[1]) | field(x, y, 2)));
            rows.resize((y + 1) * rowBytes);
        }
        std::vector<uint8_t> masks;
        for (int channel = 0; layout.masks && channel < 3; ++channel)
            append32(masks, static_cast<uint32_t>(layout.highest[channel] << layout.shift[channel]));
        const fs::path path = tempDir / std::format("{}.bmp", layout.name);
        writeBytes(path, bmpFile(width, -height, 16, layout.masks ? 3 : 0, 0, masks, rows));
        expectLoads(path, expected([&](const int x, const int y) {
            std::array<int, 3> color{};
            for (int channel = 0; channel < 3; ++channel)
                color[channel] = (field(x, y, channel) * 510 + layout.highest[channel]) / (2 * layout.highest[channel]);
            return color;
        }),
            width, height);
    }

    // truncated pixels and run length encoding are errors, not black rows
    const std::vector<uint8_t> incomplete(static_cast<size_t>(width) * 4 * 10);
    writeBytes(tempDir / "cut.bmp", bmpFile(width, height, 32, 0, 0, {}, incomplete));
    writeBytes(tempDir / "rle.bmp", bmpFile(width, height, 8, 1, 16, palette(16), incomplete));
    EXPECT_THROW(loadedPixels(tempDir / "cut.bmp"), std::runtime_error);
    EXPECT_THROW(loadedPixels(tempDir / "rle.bmp"), std::runtime_error);
}

TEST_F(WatermarkTest, LoadsDeflateTiffsAndRejectsDamagedOnes) {
    constexpr int width = 83, height = 61;
    const std::vector<uint8_t> rgb = jpegTestPattern(width, height, 3), gray = jpegTestPattern(width, height, 1);
    const fs::path path = tempDir / "image.tif";
    for (const int compression : {1, 8, 32946})
        for (const int predictor : {1, 2}) {
            if (compression == 1 && predictor == 2)
                continue;
            SCOPED_TRACE(std::format("compression {} predictor {}", compression, predictor));
            for (const int rowsPerStrip : {7, height}) {
                writeBytes(path, tiffFile({.width = width, .height = height, .compression = compression, .predictor = predictor, .rowsPerStrip = rowsPerStrip}, rgb));
                expectLoads(path, rgb, width, height);
            }
            writeBytes(path, tiffFile({.width = width, .height = height, .channels = 1, .photometric = 1, .compression = compression, .predictor = predictor}, gray));
            expectLoads(path, gray, width, height, 1);
        }

    const std::vector<uint8_t> valid = tiffFile({.width = width, .height = height, .compression = 8, .predictor = 2}, rgb);
    std::vector<uint8_t> damaged = valid;
    std::fill_n(damaged.begin() + 40, 12, uint8_t{0xFF});
    writeBytes(path, damaged);
    EXPECT_THROW(loadedPixels(path), std::runtime_error);
    writeBytes(path, {valid.begin(), valid.begin() + static_cast<ptrdiff_t>(valid.size() / 2)});
    EXPECT_THROW(loadedPixels(path), std::runtime_error);
    writeBytes(path, tiffFile({.width = width, .height = height, .compression = 50000}, rgb));
    EXPECT_THROW(loadedPixels(path), std::runtime_error);
}

TEST_F(WatermarkTest, PngTiffAndWebpOrientationsLoadUpright) {
    constexpr int width = 45, height = 70;
    const std::vector<uint8_t> displayed = jpegTestPattern(width, height, 3);
    for (int orientation = 1; orientation <= 8; ++orientation) {
        SCOPED_TRACE(orientation);
        const int storedWidth = orientation >= 5 ? height : width, storedHeight = orientation >= 5 ? width : height;
        const std::vector<uint8_t> stored = storedPixels(displayed, width, height, 3, orientation);
        const std::vector<uint8_t> exif = exifOrientationBlock(orientation);

        const fs::path tiff = tempDir / "oriented.tif";
        writeBytes(tiff, tiffFile({.width = storedWidth, .height = storedHeight, .orientation = orientation}, stored));
        expectLoads(tiff, displayed, width, height);

        const fs::path png = tempDir / "oriented.png";
        png_image image{};
        image.version = PNG_IMAGE_VERSION;
        image.width = static_cast<png_uint_32>(storedWidth);
        image.height = static_cast<png_uint_32>(storedHeight);
        image.format = PNG_FORMAT_RGB;
        ASSERT_NE(png_image_write_to_file(&image, png.string().c_str(), 0, stored.data(), 0, nullptr), 0);
        std::vector<uint8_t> chunk{'e', 'X', 'I', 'f'};
        append(chunk, exif);
        const uLong crc = crc32(0, chunk.data(), static_cast<uInt>(chunk.size()));
        chunk.insert(chunk.begin(), {0, 0, 0, static_cast<uint8_t>(exif.size())});
        for (int shift = 24; shift >= 0; shift -= 8)
            chunk.push_back(static_cast<uint8_t>(crc >> shift));
        std::vector<uint8_t> pngBytes = readBytes(png);
        // after IHDR or before IEND
        pngBytes.insert(orientation % 2 == 0 ? pngBytes.begin() + 33 : pngBytes.end() - 12, chunk.begin(), chunk.end());
        writeBytes(png, pngBytes);
        expectLoads(png, displayed, width, height);

        const fs::path webp = tempDir / "oriented.webp";
        uint8_t* encoded = nullptr;
        const size_t encodedSize = WebPEncodeLosslessRGB(stored.data(), storedWidth, storedHeight, storedWidth * 3, &encoded);
        ASSERT_GT(encodedSize, 12U);
        std::vector<uint8_t> webpBytes{'W', 'E', 'B', 'P', 'V', 'P', '8', 'X', 10, 0, 0, 0, 8, 0, 0, 0};
        for (const int size : {storedWidth - 1, storedHeight - 1})
            append(webpBytes, {static_cast<uint8_t>(size), static_cast<uint8_t>(size >> 8), 0});
        webpBytes.insert(webpBytes.end(), encoded + 12, encoded + encodedSize);
        WebPFree(encoded);
        // some writers keep the marker of JPEG files
        std::vector<uint8_t> payload = orientation % 2 == 0 ? std::vector<uint8_t>{'E', 'x', 'i', 'f', 0, 0} : std::vector<uint8_t>{};
        append(payload, exif);
        append(webpBytes, {'E', 'X', 'I', 'F'});
        append32(webpBytes, static_cast<uint32_t>(payload.size()));
        append(webpBytes, payload);
        std::vector<uint8_t> riff{'R', 'I', 'F', 'F'};
        append32(riff, static_cast<uint32_t>(webpBytes.size()));
        append(riff, webpBytes);
        writeBytes(webp, riff);
        expectLoads(webp, displayed, width, height);
    }
}

TEST_F(WatermarkTest, LoadsInterlacedAndTransparentPngs) {
    constexpr int width = 37, height = 29;
    const std::vector<uint8_t> rgb = jpegTestPattern(width, height, 3);
    std::vector<uint8_t> rgba;
    for (size_t pixel = 0; pixel < rgb.size(); pixel += 3) {
        append(rgba, {rgb.begin() + static_cast<ptrdiff_t>(pixel), rgb.begin() + static_cast<ptrdiff_t>(pixel) + 3});
        // the first color of the pattern is the transparent one
        rgba.push_back(std::equal(rgb.begin(), rgb.begin() + 3, rgb.begin() + static_cast<ptrdiff_t>(pixel)) ? 0 : 255);
    }
    const fs::path path = tempDir / "image.png";
    for (const bool interlaced : {false, true})
        for (const bool transparent : {false, true}) {
            SCOPED_TRACE(std::format("interlaced {} transparent {}", interlaced, transparent));
            writeBytes(path, pngFile(rgb, width, height, interlaced, transparent));
            const OriginalPixelData loaded = loadedPixels(path);
            ASSERT_EQ(loaded.width, width);
            ASSERT_EQ(loaded.height, height);
            ASSERT_EQ(loaded.channels, transparent ? 4 : 3);
            EXPECT_TRUE(loaded.pixels == (transparent ? rgba : rgb));
        }
    std::vector<uint8_t> damaged = pngFile(rgb, width, height, true, false);
    damaged.resize(damaged.size() / 2);
    writeBytes(path, damaged);
    EXPECT_THROW(loadedPixels(path), std::runtime_error);
}

// the files are tiny, their headers describe images of many GB
TEST_F(WatermarkTest, RejectsHugeImageHeadersBeforeDecoding) {
    const std::vector<uint8_t> rgb = jpegTestPattern(16, 16, 3);
    const fs::path png = tempDir / "huge.png";
    std::vector<uint8_t> bytes = pngFile(rgb, 16, 16, false, false);
    // width and height of IHDR, then its CRC
    for (const size_t offset : {size_t{16}, size_t{20}})
        std::copy_n(std::array<uint8_t, 4>{0, 0x0F, 0x42, 0x40}.begin(), 4, bytes.begin() + static_cast<ptrdiff_t>(offset));
    const uLong crc = crc32(0, bytes.data() + 12, 17);
    for (int byte = 0; byte < 4; ++byte)
        bytes[29 + static_cast<size_t>(byte)] = static_cast<uint8_t>(crc >> (24 - (8 * byte)));
    writeBytes(png, bytes);
    EXPECT_THROW(loadedPixels(png), std::length_error);

    const fs::path jpeg = tempDir / "huge.jpg";
    for (const bool progressive : {false, true}) {
        writeJpeg(jpeg, rgb, 16, 16, 3, 1, progressive);
        bytes = readBytes(jpeg);
        const std::array<uint8_t, 2> frameMarker{0xFF, static_cast<uint8_t>(progressive ? 0xC2 : 0xC0)};
        const auto frame = std::ranges::search(bytes, frameMarker).begin();
        ASSERT_NE(frame, bytes.end());
        std::fill_n(frame + 5, 4, uint8_t{0xF0});
        writeBytes(jpeg, bytes);
        EXPECT_THROW(loadedPixels(jpeg), std::length_error) << "progressive " << progressive;
    }

    const fs::path ppm = tempDir / "short.ppm";
    const std::string header = "P6\n16 16\n255\n";
    bytes.assign(header.begin(), header.end());
    append(bytes, rgb);
    writeBytes(ppm, bytes);
    expectLoads(ppm, rgb, 16, 16);
    bytes.pop_back();
    writeBytes(ppm, bytes);
    EXPECT_THROW(loadedPixels(ppm), std::runtime_error);
}

TEST_F(WatermarkTest, StopsJpegsWithEndlessScans) {
    const fs::path path = tempDir / "scans.jpg";
    writeJpeg(path, jpegTestPattern(64, 64, 1), 64, 64, 1, 1, true);
    const std::vector<uint8_t> valid = readBytes(path);
    // the last scan, repeated before the end marker
    const std::array<uint8_t, 2> scanMarker{0xFF, 0xDA};
    const auto lastScan = std::ranges::find_end(valid, scanMarker).begin();
    ASSERT_NE(lastScan, valid.end());
    std::vector<uint8_t> bytes(valid.begin(), valid.end() - 2);
    for (int scan = 0; scan < 200; ++scan)
        bytes.insert(bytes.end(), lastScan, valid.end() - 2);
    append(bytes, {0xFF, 0xD9});
    writeBytes(path, bytes);
    EXPECT_THROW(loadedPixels(path), std::runtime_error);
}

// nvJPEG never returns if it decodes this file
TEST_F(WatermarkTest, LoadsJpegsWithInvalidHuffmanSymbols) {
    constexpr int width = 331, height = 217;
    const fs::path path = tempDir / "huffman.jpg";
    writeJpeg(path, jpegTestPattern(width, height, 3), width, height, 3, 2, false);
    std::vector<uint8_t> bytes = readBytes(path);
    // first luma AC table, its first symbol follows 16 code counts
    const std::array<uint8_t, 5> acTable{0xFF, 0xC4, 0x00, 0xB5, 0x10};
    const auto table = std::ranges::search(bytes, acTable).begin();
    ASSERT_NE(table, bytes.end());
    *(table + 21) = 0xFF;
    writeBytes(path, bytes);
#if defined(_USE_CUDA_)
    ASSERT_FALSE(decodesWithNvJpeg(path));
#endif
    const OriginalPixelData loaded = loadedPixels(path);
    EXPECT_EQ(loaded.width, width);
    EXPECT_EQ(loaded.height, height);
}

TEST_F(WatermarkTest, IgnoresDamagedExifOffsets) {
    constexpr int width = 32, height = 24;
    const std::vector<uint8_t> gray(static_cast<size_t>(width) * height, 90);
    const fs::path path = tempDir / "exif.jpg";
    writeOrientedJpeg(path, gray, width, height, 1, 1);
    const std::vector<uint8_t> valid = readBytes(path);
    const std::array<uint8_t, 4> tag{0x12, 0x01, 3, 0};
    const auto entry = std::ranges::search(valid, tag).begin() - valid.begin();
    ASSERT_LT(entry, static_cast<ptrdiff_t>(valid.size()));
    struct Damage {
        const char* name;
        uint16_t tag;
        uint16_t type;
        uint32_t count;
        uint32_t offset;
    };
    constexpr Damage damages[] = {
        {"camera maker",     0x010F, 2, 64,         0xFFFFFFF0},
        {"long text",        0x010F, 2, 0xFFFFFFF0, 16        },
        {"resolution",       0x011A, 5, 1,          0xFFFFFFF8},
        {"camera directory", 0x8769, 4, 1,          0xFFFFFFF0},
        {"GPS directory",    0x8825, 4, 1,          0xFFFFFFF0},
        {"past the end",     0x8825, 4, 1,          0x00100000}
    };
    for (const Damage& damage : damages) {
        std::vector<uint8_t> field;
        append16(field, damage.tag);
        append16(field, damage.type);
        append32(field, damage.count);
        append32(field, damage.offset);
        std::vector<uint8_t> bytes = valid;
        std::ranges::copy(field, bytes.begin() + entry);
        writeBytes(path, bytes);
        const OriginalPixelData loaded = loadedPixels(path);
        EXPECT_EQ(loaded.width, width) << damage.name;
        EXPECT_EQ(loaded.height, height) << damage.name;
    }
}

TEST_F(WatermarkTest, RejectsPlaylistsAndHugeVideoFrames) {
    const auto openError = [](const fs::path& path) -> std::string {
        try {
            initVideo(makeVideoSettings(path.string()));
        } catch (const std::exception& error) { return error.what(); }
        return {};
    };
    const std::string video = shortVideoFixture().generic_string();
    const std::string playlists[] = {
        "ffconcat version 1.0\nfile '" + video + "'\n",
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:1\n#EXTINF:1.0,\n" + video + "\n#EXT-X-ENDLIST\n",
        "v=0\no=- 0 0 IN IP4 127.0.0.1\ns=x\nc=IN IP4 127.0.0.1\nt=0 0\nm=video 5004 RTP/AVP 96\na=rtpmap:96 H264/90000\n",
    };
    for (const std::string& text : playlists) {
        // a wrong extension does not hide the format
        for (const char* name : {"list.mkv", "list.m3u8"}) {
            const fs::path path = tempDir / name;
            writeBytes(path, {text.begin(), text.end()});
            const std::string error = openError(path);
            EXPECT_FALSE(error.empty()) << text;
            if (path.extension() == ".mkv" && !text.starts_with("#EXTM3U"))
                EXPECT_NE(error.find("playlist or a script"), std::string::npos) << error;
        }
    }
    EXPECT_EQ(openError(shortVideoFixture()), "");

    // uncompressed grayscale header, no frame data needed
    const std::string header = "YUV4MPEG2 W16384 H8192 F25:1 Ip A1:1 Cmono\nFRAME\n";
    const fs::path path = tempDir / "huge.y4m";
    writeBytes(path, {header.begin(), header.end()});
    EXPECT_NE(openError(path).find("67 megapixels"), std::string::npos) << openError(path);
}

TEST_F(WatermarkTest, RejectsCmykJpeg) {
    constexpr int width = 32;
    constexpr int height = 24;
    const fs::path path = tempDir / "cmyk.jpg";
    writeJpeg(path, jpegTestPattern(width, height, 4), width, height, 4, 1, false);
#if defined(_USE_CUDA_)
    EXPECT_FALSE(decodesWithNvJpeg(path));
#endif
    EXPECT_THROW(loadImage(session.get(), path.string()), std::runtime_error);
}

// JPEG saving (nvJPEG on CUDA, else CImg) with libjpeg's defaults: 4:2:0 color, one component gray, close to the session pixels and detectable after reloading
TEST_F(WatermarkTest, SavesJpegWithLibjpegDefaults) {
    for (const fs::path& input : {colorImage, grayImage}) {
        const std::string name = input.stem().string();
        ImageHandle jpegSession = createImageSession(defaultPassword, defaultP, defaultPsnr);
        loadImage(jpegSession.get(), input.string());
        const SessionPixelData pixels = embedAndRead(jpegSession.get());
        saveImage(jpegSession.get(), (tempDir / (name + ".jpg")).string());
        const fs::path saved = tempDir / (name + "W_ME.jpg");
        const DecodedJpeg decoded = decodeJpeg(saved);
        ASSERT_EQ(decoded.width, pixels.width) << name;
        ASSERT_EQ(decoded.height, pixels.height) << name;
        ASSERT_EQ(decoded.components, pixels.channels) << name;
        EXPECT_EQ(decoded.lumaSampling, pixels.channels == 3 ? 2 : 1) << name;
        // the session pixels are column-major planes
        const size_t planeSize = static_cast<size_t>(pixels.width) * pixels.height;
        double difference = 0.0;
        for (int y = 0; y < pixels.height; ++y)
            for (int x = 0; x < pixels.width; ++x)
                for (int channel = 0; channel < pixels.channels; ++channel) {
                    const int savedValue = decoded.pixels[(static_cast<size_t>(y) * pixels.width + x) * pixels.channels + channel];
                    const int sessionValue = pixels.pixels[channel * planeSize + static_cast<size_t>(x) * pixels.height + y];
                    difference += std::abs(savedValue - sessionValue);
                }
        const double meanDifference = difference / static_cast<double>(planeSize * pixels.channels);
        EXPECT_LT(meanDifference, pixels.channels == 3 ? 2.5 : 0.25) << name;
        ImageHandle reloaded = createImageSession(defaultPassword, defaultP, defaultPsnr);
        loadImage(reloaded.get(), saved.string());
        EXPECT_GT(detectLoadedImage(reloaded.get()), 0.5f) << name;
    }
}

// batch saves run on many threads (they share a few nvJPEG encoders on CUDA): every file is complete and the same
TEST_F(WatermarkTest, SavesJpegsFromSeveralThreadsAtOnce) {
    embedImage(session.get());
    finish();
    constexpr int threads = 6;
    std::vector<std::future<void>> saves;
    for (int i = 0; i < threads; ++i)
        saves.push_back(std::async(std::launch::async, [&, i] { saveImage(session.get(), (tempDir / std::format("parallel_{}.jpg", i)).string()); }));
    for (auto& save : saves)
        save.get();
    const std::vector<uint8_t> first = readBytes(tempDir / "parallel_0W_ME.jpg");
    ASSERT_FALSE(first.empty());
    for (int i = 1; i < threads; ++i)
        EXPECT_TRUE(readBytes(tempDir / std::format("parallel_{}W_ME.jpg", i)) == first) << i;
}

TEST_F(WatermarkTest, RejectsHighBitDepthVideoDetection) {
    VideoSettings settings = makeVideoSettings(shortVideoFixture().string());
    settings.psnr = defaultPsnr;
    settings.encodeOptions.clear();

    VideoHandle video = initVideo(settings);
    EXPECT_THROW(detectVideo(video.get()), std::runtime_error);
}

#if defined(_USE_OPENCL_) || defined(_USE_CUDA_)
namespace {
// the GPU HDR contract (FFmpeg's zscale + tonemap=mobius rendering) on the CPU: R'G'B' of a P010 luma sample and its interpolated 10-bit chroma
std::array<float, 3> hdrReference(const uint16_t y, const std::array<float, 2>& chroma, const video_utils::MobiusParams& mobius) {
    // the tables cover [0, 2], beyond 1 the curves are extended like zimg's
    const auto curve = [](const float* table, const float value) {
        const float position = std::clamp(value, 0.0f, 2.0f) * 1023.0f;
        const int lower = static_cast<int>(position);
        return std::fma(table[std::min(lower + 1, 2046)] - table[lower], position - lower, table[lower]);
    };
    const auto gamma = [&](const float value) { return curve(bt1886LUT, value); };
    const auto pq = [&](const float value) { return curve(pqEotfLUT, value); };
    const float Y = std::fma(static_cast<float>(y >> 6), 1.0f / 876.0f, -64.0f / 876.0f);
    const float Cb = std::fma(chroma[0], 1.0f / 896.0f, -512.0f / 896.0f);
    const float Cr = std::fma(chroma[1], 1.0f / 896.0f, -512.0f / 896.0f);
    std::array<float, 3> rgb{pq(std::fma(1.4746f, Cr, Y)), pq(std::fma(-0.16455f, Cb, std::fma(-0.57135f, Cr, Y))), pq(std::fma(1.8814f, Cb, Y))};
    const float luminance = std::fma(0.2627f, rgb[0], std::fma(0.6780f, rgb[1], 0.0593f * rgb[2]));
    const float desaturation = std::max(luminance - 2.0f, 1.0e-6f) / std::max(luminance, 1.0e-6f);
    for (auto& channel : rgb)
        channel = std::fma(desaturation, luminance - channel, channel);
    const float peak = std::max({rgb[0], rgb[1], rgb[2]});
    const float mapped = peak <= 0.3f ? peak : mobius.k * (peak + mobius.a) / (peak + mobius.b);
    for (auto& channel : rgb)
        channel *= peak > 1.0e-6f ? mapped / peak : 0.0f;
    return {gamma(std::fma(1.6605f, rgb[0], std::fma(-0.5876f, rgb[1], -0.0728f * rgb[2]))), gamma(std::fma(-0.1246f, rgb[0], std::fma(1.1329f, rgb[1], -0.0083f * rgb[2]))),
        gamma(std::fma(-0.0182f, rgb[0], std::fma(-0.1006f, rgb[1], 1.1187f * rgb[2])))};
}
float reference709Luma(const std::array<float, 3>& rgb) { return std::fma(0.2126f, rgb[0], std::fma(0.7152f, rgb[1], 0.0722f * rgb[2])); }
} // namespace

// the GPU HDR conversion matches the CPU transcription of the contract: bilinear chroma at the siting (edges replicated), tonemapping per pixel,
// zimg's 2:1 bilinear chroma filter and rounding. The 34x18 frame has partial GPU tiles
TEST(GpuHdrTest, MatchesTheHdrContractForColoredPixelsPeaksAndChromaSitings) {
    constexpr int width = 34, height = 18, pixels = width * height, chromaWidth = width / 2, chromaHeight = height / 2;
    std::vector<uint16_t> source(pixels * 3 / 2), interleaved(pixels / 2);
    for (int index = 0; index < pixels; ++index)
        source[index] = static_cast<uint16_t>(((index * 37 + index / width * 71) % 1024) << 6);
    for (int index = 0; index < pixels / 4; ++index) {
        source[pixels + index] = interleaved[index * 2] = static_cast<uint16_t>(((index * 113 + 79) % 1024) << 6);
        source[pixels + pixels / 4 + index] = interleaved[index * 2 + 1] = static_cast<uint16_t>(((index * 61 + 257) % 1024) << 6);
    }
    const auto chromaAt = [&](const int x, const int y, const video_utils::ChromaSiting& siting) {
        const float u = (x - siting.x) * 0.5f, v = (y - siting.y) * 0.5f;
        const int u0 = static_cast<int>(std::floor(u)), v0 = static_cast<int>(std::floor(v));
        const auto sample = [&](const int plane, const int cx, const int cy) {
            return static_cast<float>(source[pixels + plane * pixels / 4 + std::clamp(cy, 0, chromaHeight - 1) * chromaWidth + std::clamp(cx, 0, chromaWidth - 1)] >> 6);
        };
        std::array<float, 2> chroma{};
        for (int plane = 0; plane < 2; ++plane) {
            const float top = std::lerp(sample(plane, u0, v0), sample(plane, u0 + 1, v0), u - u0);
            const float bottom = std::lerp(sample(plane, u0, v0 + 1), sample(plane, u0 + 1, v0 + 1), u - u0);
            chroma[plane] = std::lerp(top, bottom, v - v0);
        }
        return chroma;
    };
    const auto weight = [](const int offset, const float site) { return std::max(0.0f, 1.0f - std::abs(offset - site) * 0.5f) * 0.5f; };
    const auto devices = getAvailableDevices();
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex)));
        SCOPED_TRACE(devices[deviceIndex]);
#if defined(_USE_OPENCL_)
        auto& manager = OclQueueManager::getInstance();
        cl::Buffer input(manager.getContext(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, source.size() * sizeof(uint16_t), source.data());
        cl::Buffer floatOutput(manager.getContext(), CL_MEM_READ_WRITE, pixels * sizeof(float));
        OclHdrTonemap converter(width, height, manager.getQueueRaw());
#else
        const auto stream = CudaStreamManager::getInstance().getComputeStream();
        CudaArray<uint16_t> ySource(height, width, source.data(), stream), uvSource(height / 2, width, interleaved.data(), stream);
        CudaArray<uint8_t> yOutput(height, width, stream), uvOutput(height / 2, width, stream);
        CudaArray<float> floatOutput(height, width, stream);
#endif
        for (const auto siting : {
                 video_utils::ChromaSiting{0.0f, 0.5f},
                 video_utils::ChromaSiting{0.0f, 0.0f},
                 video_utils::ChromaSiting{0.5f, 0.5f}
        })
            for (const float peak : {1.0f, 4.0f, 10.0f, 40.0f, 100.0f}) {
                SCOPED_TRACE(std::format("siting ({}, {}) peak {}", siting.x, siting.y, peak));
                const auto mobius = video_utils::MobiusParams::fromHdrPeak(peak);
                std::vector<uint8_t> actual(pixels * 3 / 2);
                std::vector<float> luma(pixels);
#if defined(_USE_OPENCL_)
                const auto& output = converter.convert(input, mobius, siting, floatOutput);
                manager.getQueue().enqueueReadBuffer(output, CL_TRUE, 0, actual.size(), actual.data());
                manager.getQueue().enqueueReadBuffer(floatOutput, CL_TRUE, 0, luma.size() * sizeof(float), luma.data());
#else
                cuda_utils::launchP010HdrToSdrKernel(
                    ySource.data(), width * 2, uvSource.data(), width * 2, yOutput.data(), width, floatOutput.data(), uvOutput.data(), width, width, height, siting, mobius, stream);
                yOutput.toHost(actual.data());
                floatOutput.toHost(luma.data());
                std::vector<uint8_t> uv(pixels / 2);
                uvOutput.toHost(uv.data());
                for (int index = 0; index < pixels / 4; ++index) {
                    actual[pixels + index] = uv[index * 2];
                    actual[pixels + pixels / 4 + index] = uv[index * 2 + 1];
                }
#endif
                // reference R'G'B' -> Y and full resolution Cb/Cr of every pixel
                std::vector<float> lumaReference(pixels), cbReference(pixels), crReference(pixels);
                for (int y = 0; y < height; ++y)
                    for (int x = 0; x < width; ++x) {
                        const auto rgb = hdrReference(source[y * width + x], chromaAt(x, y, siting), mobius);
                        const float Y = reference709Luma(rgb);
                        lumaReference[y * width + x] = std::clamp(std::fma(Y, 219.0f, 16.0f), 0.0f, 255.0f);
                        cbReference[y * width + x] = (rgb[2] - Y) * (1.0f / 1.8556f);
                        crReference[y * width + x] = (rgb[0] - Y) * (1.0f / 1.5748f);
                    }
                int maximumByteError = 0;
                float maximumFloatError = 0.0f;
                for (int y = 0; y < height; ++y)
                    for (int x = 0; x < width; ++x) {
                        const float expected = lumaReference[y * width + x];
                        maximumByteError = std::max(maximumByteError, std::abs(static_cast<int>(actual[y * width + x]) - static_cast<int>(std::lround(expected))));
                        ASSERT_TRUE(std::isfinite(luma[x * height + y]));
                        maximumFloatError = std::max(maximumFloatError, std::abs(luma[x * height + y] - expected));
                    }
                for (int cy = 0; cy < chromaHeight; ++cy)
                    for (int cx = 0; cx < chromaWidth; ++cx) {
                        float cb = 0.0f, cr = 0.0f;
                        for (int dy = -1; dy <= 2; ++dy)
                            for (int dx = -1; dx <= 2; ++dx) {
                                const int x = std::clamp(2 * cx + dx, 0, width - 1), y = std::clamp(2 * cy + dy, 0, height - 1);
                                const float tap = weight(dx, siting.x) * weight(dy, siting.y);
                                cb += tap * cbReference[y * width + x];
                                cr += tap * crReference[y * width + x];
                            }
                        const auto expectedU = std::lround(std::clamp(std::fma(cb, 224.0f, 128.0f), 0.0f, 255.0f));
                        const auto expectedV = std::lround(std::clamp(std::fma(cr, 224.0f, 128.0f), 0.0f, 255.0f));
                        maximumByteError = std::max({maximumByteError, std::abs(static_cast<int>(actual[pixels + cy * chromaWidth + cx]) - static_cast<int>(expectedU)),
                            std::abs(static_cast<int>(actual[pixels + pixels / 4 + cy * chromaWidth + cx]) - static_cast<int>(expectedV))});
                    }
                EXPECT_LE(maximumByteError, 1);
                EXPECT_LE(maximumFloatError, 0.02f);
            }
    }
}

#if defined(_USE_CUDA_)
TEST(GpuHdrTest, RejectsOddDimensionsAndUsesPlanar10UvPitch) {
    ASSERT_TRUE(initializeEnvironment(0));
    const auto stream = CudaStreamManager::getInstance().getComputeStream();
    constexpr int width = 34, height = 18, chromaWidth = width / 2, chromaHeight = height / 2;
    constexpr int paddedChromaWidth = chromaWidth + 16;
    const auto mobius = video_utils::MobiusParams::fromHdrPeak(10.0f);
    const video_utils::ChromaSiting siting{0.0f, 0.5f};

    std::vector<uint16_t> yHost(width * height), uvTight(chromaWidth * chromaHeight * 2), uvPadded(paddedChromaWidth * chromaHeight * 2, 0xFFFFu);
    for (int i = 0; i < width * height; ++i)
        yHost[i] = static_cast<uint16_t>((i * 41) & 0x3FFu);
    for (int p = 0; p < 2; ++p)
        for (int cy = 0; cy < chromaHeight; ++cy)
            for (int cx = 0; cx < chromaWidth; ++cx) {
                const uint16_t val = static_cast<uint16_t>((p * 300 + cy * 37 + cx * 19) & 0x3FFu);
                uvTight[(p * chromaHeight + cy) * chromaWidth + cx] = val;
                uvPadded[(p * chromaHeight + cy) * paddedChromaWidth + cx] = val;
            }
    CudaArray<uint16_t> yDev(height, width, yHost.data(), stream);
    CudaArray<uint16_t> uvTightDev(chromaHeight * 2, chromaWidth, uvTight.data(), stream);
    CudaArray<uint16_t> uvPaddedDev(chromaHeight * 2, paddedChromaWidth, uvPadded.data(), stream);
    CudaArray<uint8_t> yOutTight(height, width, stream), yOutPadded(height, width, stream);
    CudaArray<uint8_t> uvOutTight(chromaHeight, width, stream), uvOutPadded(chromaHeight, width, stream);

    EXPECT_THROW(
        cuda_utils::launchP010HdrToSdrKernel(yDev.data(), width * 2, uvTightDev.data(), width, yOutTight.data(), width, nullptr, uvOutTight.data(), width, 33, height, siting, mobius, stream, true),
        std::invalid_argument);
    cuda_utils::launchP010HdrToSdrKernel(yDev.data(), width * 2, uvTightDev.data(), width, yOutTight.data(), width, nullptr, uvOutTight.data(), width, width, height, siting, mobius, stream, true);
    cuda_utils::launchP010HdrToSdrKernel(
        yDev.data(), width * 2, uvPaddedDev.data(), paddedChromaWidth * 2, yOutPadded.data(), width, nullptr, uvOutPadded.data(), width, width, height, siting, mobius, stream, true);

    std::vector<uint8_t> tightY(width * height), paddedY(width * height), tightUv(chromaHeight * width), paddedUv(chromaHeight * width);
    yOutTight.toHost(tightY.data());
    yOutPadded.toHost(paddedY.data());
    uvOutTight.toHost(tightUv.data());
    uvOutPadded.toHost(paddedUv.data());
    EXPECT_EQ(tightY, paddedY);
    EXPECT_EQ(tightUv, paddedUv);
}
#endif
#endif

#if defined(_USE_OPENCL_)
// manual timing of the HDR conversion of a 4K frame on every device: --gtest_also_run_disabled_tests --gtest_filter=*HdrConversionTiming*
TEST(OpenCLVideoTest, DISABLED_HdrConversionTiming) {
    constexpr int width = 3840, height = 2160, pixels = width * height;
    std::vector<uint16_t> source(pixels * 3 / 2);
    for (int index = 0; index < pixels * 3 / 2; ++index)
        source[index] = static_cast<uint16_t>((index < pixels ? 300 + (index * 7 + index / width * 3) % 500 : 420 + (index * 5) % 180) << 6);
    const auto devices = getAvailableDevices();
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex)));
        auto& manager = OclQueueManager::getInstance();
        cl::Buffer input(manager.getContext(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, source.size() * sizeof(uint16_t), source.data());
        cl::Buffer floatOutput(manager.getContext(), CL_MEM_READ_WRITE, pixels * sizeof(float));
        OclHdrTonemap converter(width, height, manager.getQueueRaw());
        const auto mobius = video_utils::MobiusParams::fromHdrPeak(10.0f);
        for (const bool floatLuma : {false, true}) {
            converter.convert(input, mobius, {0.0f, 0.5f}, floatLuma ? floatOutput : cl::Buffer{});
            manager.getQueue().finish();
            constexpr int runs = 50;
            const auto start = std::chrono::steady_clock::now();
            for (int run = 0; run < runs; ++run)
                converter.convert(input, mobius, {0.0f, 0.5f}, floatLuma ? floatOutput : cl::Buffer{});
            manager.getQueue().finish();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / runs;
            std::cout << std::format("{}: {:.3f} ms per 4K frame{}\n", devices[deviceIndex], ms, floatLuma ? " (with float luma)" : "");
        }
    }
}

TEST(OpenCLVideoTest, PacksEncoderPlanesExactlyAndRetainsEarlierOutputSurfaces) {
    using namespace video_utils;
    const auto devices = getAvailableDevices();
    int checked = 0;
    for (size_t index = 0; index < devices.size(); ++index) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(index)));
        auto& manager = OclQueueManager::getInstance();
        const auto interop = manager.getVideoInterop();
        if (!interop)
            continue;
        SCOPED_TRACE(devices[index]);
        constexpr int width = 66, height = 34;
        constexpr size_t pixels = width * height;
        AVBufferRefPtr device(interop->createDevice());
        AVBufferRefPtr frames(av_hwframe_ctx_alloc(device.get()));
        ASSERT_TRUE(frames);
        auto* context = reinterpret_cast<AVHWFramesContext*>(frames->data);
        context->format = AV_PIX_FMT_D3D11;
        context->sw_format = AV_PIX_FMT_NV12;
        context->width = width;
        context->height = height;
        static_cast<AVD3D11VAFramesContext*>(context->hwctx)->BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_VIDEO_ENCODER;
        ASSERT_GE(av_hwframe_ctx_init(frames.get()), 0);
        auto output = interop->createOutput(frames.get(), manager.getQueueRaw());
        AVFramePtr source(av_frame_alloc());
        source->format = AV_PIX_FMT_YUV420P;
        source->width = width;
        source->height = height;
        ASSERT_GE(av_frame_get_buffer(source.get(), 64), 0);
        std::vector<uint8_t> planar(pixels * 3 / 2), replacement(pixels);
        for (size_t position = 0; position < replacement.size(); ++position)
            replacement[position] = static_cast<uint8_t>((position * 11 + 19) % 256);
        for (int plane = 0; plane < 3; ++plane) {
            const int planeWidth = plane == 0 ? width : width / 2, planeHeight = plane == 0 ? height : height / 2;
            const size_t offset = plane == 0 ? 0 : pixels + (plane - 1) * pixels / 4;
            for (int row = 0; row < planeHeight; ++row)
                for (int col = 0; col < planeWidth; ++col)
                    source->data[plane][row * source->linesize[plane] + col] = planar[offset + row * planeWidth + col] = static_cast<uint8_t>((row * 13 + col * 7 + plane * 73) % 256);
        }
        cl::Buffer packed(manager.getContext(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, planar.size(), planar.data());
        cl::Buffer luma(manager.getContext(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, replacement.size(), replacement.data());
        AVFramePtr first(output->copyFrom(source.get()));
        AVFramePtr modified(output->copyFrom(packed, luma));
        AVFramePtr copied(output->copyFrom(first.get()));
        AVFramePtr uploaded(output->copyFrom(source.get(), luma));
        const std::array<std::pair<const char*, AVFrame*>, 4> outputs{
            {{"CPU upload", first.get()}, {"OpenCL buffer", modified.get()}, {"D3D11 copy", copied.get()}, {"CPU upload with luma", uploaded.get()}}
        };
        for (const auto& [name, frame] : outputs) {
            SCOPED_TRACE(name);
            output->waitUntilCopied(frame);
            AVFramePtr readback(av_frame_alloc());
            ASSERT_GE(av_hwframe_transfer_data(readback.get(), frame, 0), 0);
            ASSERT_EQ(readback->format, AV_PIX_FMT_NV12);
            int lumaError = 0, chromaError = 0;
            for (int row = 0; row < height; ++row)
                for (int col = 0; col < width; ++col) {
                    const size_t offset = row * width + col;
                    const int expected = frame == modified.get() || frame == uploaded.get() ? replacement[offset] : planar[offset];
                    lumaError = std::max(lumaError, std::abs(static_cast<int>(readback->data[0][row * readback->linesize[0] + col]) - expected));
                }
            for (int row = 0; row < height / 2; ++row)
                for (int col = 0; col < width; ++col) {
                    const size_t offset = pixels + (col % 2) * pixels / 4 + row * (width / 2) + col / 2;
                    chromaError = std::max(chromaError, std::abs(static_cast<int>(readback->data[1][row * readback->linesize[1] + col]) - planar[offset]));
                }
            EXPECT_EQ(lumaError, 0);
            EXPECT_EQ(chromaError, 0);
        }
        cl::Buffer shortLuma(manager.getContext(), CL_MEM_READ_ONLY, pixels - 1);
        std::future<bool> rejectedUpload;
        cl::UserEvent gate(manager.getContext());
        struct ReleaseGate {
            cl_event event;
            ~ReleaseGate() { clSetUserEventStatus(event, CL_COMPLETE); }
        } releaseGate{gate()};
        const std::vector<cl::Event> waits{gate};
        manager.getQueue().enqueueBarrierWithWaitList(&waits);
        std::promise<void> started;
        auto startedFuture = started.get_future();
        const auto owner = OclQueueManager::current();
        rejectedUpload = std::async(std::launch::async, [&] {
            const OclQueueManager::Binding binding(owner);
            started.set_value();
            try {
                AVFramePtr unexpected(output->copyFrom(source.get(), shortLuma));
                return false;
            } catch (const std::invalid_argument&) { return true; }
        });
        startedFuture.wait();
        const auto earlyExit = rejectedUpload.wait_for(std::chrono::milliseconds(100));
        ASSERT_EQ(clSetUserEventStatus(gate(), CL_COMPLETE), CL_SUCCESS);
        EXPECT_TRUE(rejectedUpload.get());
        EXPECT_EQ(earlyExit, std::future_status::timeout) << "Upload failure must wait for queued reads of the CPU frame";
        ++checked;
    }
    if (!checked)
        GTEST_SKIP() << "No OpenCL D3D11-sharing GPU";
}

TEST(OpenCLVideoTest, QsvPackedChromaSurfacesPreservePlanesAndEarlierFrames) {
    using namespace video_utils;
    const auto devices = getAvailableDevices();
    int checked = 0;
    for (size_t index = 0; index < devices.size(); ++index) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(index)));
        auto& manager = OclQueueManager::getInstance();
        const auto interop = manager.getVideoInterop();
        if (!interop || manager.getDevice().getInfo<CL_DEVICE_VENDOR_ID>() != 0x8086)
            continue;
        AVBufferRefPtr d3d(interop->createDevice());
        AVBufferRef* rawQsv = nullptr;
        if (av_hwdevice_ctx_create_derived(&rawQsv, AV_HWDEVICE_TYPE_QSV, d3d.get(), 0) < 0)
            continue;
        AVBufferRefPtr qsv(rawQsv);
        for (const auto format : {AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P}) {
            SCOPED_TRACE(std::string(av_get_pix_fmt_name(format)) + " on " + devices[index]);
            constexpr int width = 34, height = 18, pixels = width * height;
            const int chromaWidth = format == AV_PIX_FMT_YUV444P ? width : width / 2;
            const int chromaSamples = chromaWidth * height;
            AVBufferRefPtr frames(av_hwframe_ctx_alloc(qsv.get()));
            auto* fc = reinterpret_cast<AVHWFramesContext*>(frames->data);
            fc->format = AV_PIX_FMT_QSV;
            fc->sw_format = format == AV_PIX_FMT_YUV444P ? AV_PIX_FMT_VUYX : AV_PIX_FMT_YUYV422;
            fc->width = width;
            fc->height = height;
            fc->initial_pool_size = 0;
            if (av_hwframe_ctx_init(frames.get()) < 0)
                continue;
            auto output = interop->createOutput(frames.get(), manager.getQueueRaw());
            AVFramePtr source(av_frame_alloc());
            source->format = format;
            source->width = width;
            source->height = height;
            ASSERT_GE(av_frame_get_buffer(source.get(), 64), 0);
            std::vector<uint8_t> planar(pixels + 2 * chromaSamples), replacement(pixels);
            for (int plane = 0; plane < 3; ++plane)
                for (int row = 0; row < height; ++row)
                    for (int col = 0; col < (plane == 0 ? width : chromaWidth); ++col) {
                        const auto value = static_cast<uint8_t>((plane * 53 + row * 3 + col) % 256);
                        source->data[plane][row * source->linesize[plane] + col] = value;
                        planar[(plane == 0 ? 0 : pixels + (plane - 1) * chromaSamples) + row * (plane == 0 ? width : chromaWidth) + col] = value;
                    }
            for (int pixel = 0; pixel < pixels; ++pixel)
                replacement[pixel] = static_cast<uint8_t>(255 - planar[pixel]);
            cl::Buffer packed(manager.getContext(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, planar.size(), planar.data());
            cl::Buffer luma(manager.getContext(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, replacement.size(), replacement.data());
            AVFramePtr first(output->copyFrom(source.get())), modified(output->copyFrom(packed, luma));
            source->format = format == AV_PIX_FMT_YUV444P ? AV_PIX_FMT_YUVJ444P : AV_PIX_FMT_YUVJ422P;
            AVFramePtr uploaded(output->copyFrom(source.get(), luma));
            output->waitUntilCopied(first.get());
            AVFramePtr mapped(av_frame_alloc());
            mapped->format = AV_PIX_FMT_D3D11;
            ASSERT_GE(av_hwframe_map(mapped.get(), first.get(), AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_DIRECT), 0);
            AVFramePtr copied(output->copyFrom(mapped.get()));
            for (const auto* frame : {first.get(), modified.get(), uploaded.get(), copied.get()}) {
                output->waitUntilCopied(frame);
                AVFramePtr host(av_frame_alloc());
                ASSERT_GE(av_hwframe_transfer_data(host.get(), frame, 0), 0);
                ASSERT_EQ(host->format, fc->sw_format);
                int maximumError = 0;
                for (int row = 0; row < height; ++row)
                    for (int col = 0; col < width; ++col) {
                        const auto* pixel = host->data[0] + row * host->linesize[0] + col * (format == AV_PIX_FMT_YUV444P ? 4 : 2);
                        const int y = format == AV_PIX_FMT_YUV444P ? pixel[2] : pixel[0];
                        const int expectedY = frame == modified.get() || frame == uploaded.get() ? replacement[row * width + col] : planar[row * width + col];
                        maximumError = std::max(maximumError, std::abs(y - expectedY));
                        if (format == AV_PIX_FMT_YUV444P || col % 2 == 0) {
                            const int cx = format == AV_PIX_FMT_YUV444P ? col : col / 2;
                            const int u = pixel[1], v = format == AV_PIX_FMT_YUV444P ? pixel[0] : pixel[3];
                            maximumError = std::max({maximumError, std::abs(u - planar[pixels + row * chromaWidth + cx]), std::abs(v - planar[pixels + chromaSamples + row * chromaWidth + cx])});
                        }
                    }
                EXPECT_EQ(maximumError, 0);
            }
            ++checked;
        }
    }
    if (!checked)
        GTEST_SKIP() << "No QSV packed-chroma frame pool";
}

TEST(OpenCLVideoTest, PackedDecoderTexturesPreserveChromaAndConvertTo420) {
    using namespace video_utils;
    int checked = 0;
    const auto devices = getAvailableDevices();
    for (size_t index = 0; index < devices.size(); ++index) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(index)));
        auto& manager = OclQueueManager::getInstance();
        const auto interop = manager.getVideoInterop();
        if (!interop)
            continue;
        AVBufferRefPtr device(interop->createDevice());
        auto* dx = static_cast<AVD3D11VADeviceContext*>(reinterpret_cast<AVHWDeviceContext*>(device->data)->hwctx);
        for (const auto textureFormat : {DXGI_FORMAT_YUY2, DXGI_FORMAT_Y210, DXGI_FORMAT_AYUV, DXGI_FORMAT_Y410}) {
            SCOPED_TRACE(devices[index] + " DXGI " + std::to_string(textureFormat));
            constexpr int width = 34, height = 18, pixels = width * height;
            const bool is422 = textureFormat == DXGI_FORMAT_YUY2 || textureFormat == DXGI_FORMAT_Y210;
            const int cw = is422 ? width / 2 : width;
            const int pitch = width * (textureFormat == DXGI_FORMAT_YUY2 ? 2 : 4);
            std::vector<uint8_t> data(static_cast<size_t>(pitch) * height);
            for (int row = 0; row < height; ++row)
                for (int col = 0; col < width; ++col) {
                    const unsigned y = fixtureSample(0, row, col, 0), u = fixtureSample(1, row, is422 ? col / 2 : col, 0), v = fixtureSample(2, row, is422 ? col / 2 : col, 0);
                    auto* pixel = data.data() + row * pitch;
                    if (textureFormat == DXGI_FORMAT_YUY2) {
                        pixel[col * 2] = static_cast<uint8_t>(y);
                        pixel[col * 2 + 1] = static_cast<uint8_t>(col % 2 ? v : u);
                    } else if (textureFormat == DXGI_FORMAT_Y210) {
                        auto* words = reinterpret_cast<uint16_t*>(pixel);
                        words[col * 2] = static_cast<uint16_t>(y << 8);
                        words[col * 2 + 1] = static_cast<uint16_t>((col % 2 ? v : u) << 8);
                    } else if (textureFormat == DXGI_FORMAT_AYUV) {
                        pixel[col * 4] = static_cast<uint8_t>(v);
                        pixel[col * 4 + 1] = static_cast<uint8_t>(u);
                        pixel[col * 4 + 2] = static_cast<uint8_t>(y);
                        pixel[col * 4 + 3] = 255;
                    } else {
                        reinterpret_cast<uint32_t*>(pixel)[col] = (u << 2) | (y << 12) | (v << 22) | (3u << 30);
                    }
                }
            D3D11_TEXTURE2D_DESC desc{};
            desc.Width = width;
            desc.Height = height;
            desc.MipLevels = desc.ArraySize = desc.SampleDesc.Count = 1;
            desc.Format = textureFormat;
            desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            D3D11_SUBRESOURCE_DATA initial{data.data(), static_cast<UINT>(pitch), 0};
            ID3D11Texture2D* raw = nullptr;
            if (FAILED(dx->device->CreateTexture2D(&desc, &initial, &raw)))
                continue;
            const auto release = [](ID3D11Texture2D* texture) { texture->Release(); };
            std::unique_ptr<ID3D11Texture2D, decltype(release)> texture(raw, release);
            D3D11_SHADER_RESOURCE_VIEW_DESC view{};
            view.Format = textureFormat == DXGI_FORMAT_Y210 ? DXGI_FORMAT_R16G16B16A16_UINT : textureFormat == DXGI_FORMAT_Y410 ? DXGI_FORMAT_R10G10B10A2_UINT : DXGI_FORMAT_R8G8B8A8_UINT;
            view.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            view.Texture2D.MipLevels = 1;
            ID3D11ShaderResourceView* supportedView = nullptr;
            if (FAILED(dx->device->CreateShaderResourceView(texture.get(), &view, &supportedView)))
                continue;
            supportedView->Release();
            AVFramePtr frame(av_frame_alloc());
            frame->format = AV_PIX_FMT_D3D11;
            frame->width = width;
            frame->height = height;
            frame->color_trc = AVCOL_TRC_BT709;
            frame->data[0] = reinterpret_cast<uint8_t*>(texture.get());
            for (const bool subsample : {false, true}) {
                const auto format = subsample ? AV_PIX_FMT_YUV420P : is422 ? AV_PIX_FMT_YUV422P : AV_PIX_FMT_YUV444P;
                const int outputWidth = subsample ? width / 2 : cw, outputHeight = subsample ? height / 2 : height;
                auto copy = interop->createFrame(frame.get(), manager.getQueueRaw(), false, format);
                const auto& buffer = copy->copyFrom(frame.get());
                std::vector<uint8_t> actual(pixels + 2 * outputWidth * outputHeight);
                manager.getQueue().enqueueReadBuffer(buffer, CL_TRUE, 0, actual.size(), actual.data());
                int maximumError = 0;
                for (int row = 0; row < height; ++row)
                    for (int col = 0; col < width; ++col)
                        maximumError = std::max(maximumError, std::abs(actual[row * width + col] - fixtureSample(0, row, col, 0)));
                for (int plane = 1; plane < 3; ++plane)
                    for (int row = 0; row < outputHeight; ++row)
                        for (int col = 0; col < outputWidth; ++col) {
                            int sum = 0;
                            const int sx = cw / outputWidth, sy = height / outputHeight;
                            for (int dy = 0; dy < sy; ++dy)
                                for (int dx = 0; dx < sx; ++dx)
                                    sum += fixtureSample(plane, row * sy + dy, col * sx + dx, 0);
                            const int expected = (sum + sx * sy / 2) / (sx * sy);
                            maximumError = std::max(maximumError, std::abs(actual[pixels + (plane - 1) * outputWidth * outputHeight + row * outputWidth + col] - expected));
                        }
                EXPECT_EQ(maximumError, 0);
            }
            ++checked;
        }
    }
    if (!checked)
        GTEST_SKIP() << "No compatible packed-video texture views";
}

TEST_F(WatermarkTest, HeldHardwareDecoderFrameIsNotOverwrittenByLaterFrames) {
    using namespace video_utils;
    session.reset();
    const auto input = tempDir / "decoder-pool.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true, "libx264");
    const auto devices = getAvailableDevices();
    int checked = 0;
    for (size_t index = 0; index < devices.size(); ++index) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(index)));
        auto settings = makeVideoSettings(input.string());
        settings.useHwDecoder = true;
        auto video = initVideo(settings);
        if (!video->useHwDecoder)
            continue;
        SCOPED_TRACE(devices[index]);
        AVFramePtr frame(av_frame_alloc()), held, before(av_frame_alloc()), after(av_frame_alloc());
        AVPacketPtr packet(av_packet_alloc());
        int frames = 0;
        const auto drain = [&] {
            int result;
            while ((result = avcodec_receive_frame(video->inputDecoderCtx.get(), frame.get())) >= 0) {
                ++frames;
                if (!held) {
                    held.reset(av_frame_clone(frame.get()));
                    ASSERT_TRUE(held);
                    ASSERT_GE(av_hwframe_transfer_data(before.get(), held.get(), 0), 0);
                } else {
                    EXPECT_FALSE(frame->data[0] == held->data[0] && frame->data[1] == held->data[1]);
                }
                av_frame_unref(frame.get());
            }
            EXPECT_TRUE(result == AVERROR(EAGAIN) || result == AVERROR_EOF);
        };
        while (av_read_frame(video->inputFormatCtx.get(), packet.get()) >= 0) {
            if (packet->stream_index == video->videoStreamIndex) {
                ASSERT_GE(avcodec_send_packet(video->inputDecoderCtx.get(), packet.get()), 0);
                drain();
            }
            av_packet_unref(packet.get());
        }
        ASSERT_GE(avcodec_send_packet(video->inputDecoderCtx.get(), nullptr), 0);
        drain();
        ASSERT_EQ(frames, 100);
        ASSERT_TRUE(held);
        ASSERT_GE(av_hwframe_transfer_data(after.get(), held.get(), 0), 0);
        for (int plane = 0; plane < 2; ++plane)
            for (int row = 0; row < (plane == 0 ? held->height : held->height / 2); ++row)
                ASSERT_EQ(std::memcmp(before->data[plane] + row * before->linesize[plane], after->data[plane] + row * after->linesize[plane], held->width), 0);
        ++checked;
    }
    if (!checked)
        GTEST_SKIP() << "No D3D11 hardware decoder";
}

TEST_F(WatermarkTest, HardwareVideoEncodersHandleGpuAndCpuDecodeAndWatermarkIntervals) {
    session.reset();
    const auto input = tempDir / "encode-source.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true, "libx264");
    const auto devices = getAvailableDevices();
    for (size_t index = 0; index < devices.size(); ++index) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(index)));
        auto& manager = OclQueueManager::getInstance();
        if (!manager.getVideoInterop())
            continue;
        const auto vendor = manager.getDevice().getInfo<CL_DEVICE_VENDOR_ID>();
        if (vendor != 0x8086 && vendor != 0x1002 && vendor != 0x10de)
            continue;
        const auto encoders = vendor == 0x8086   ? std::vector<std::string>{"h264_qsv", "hevc_qsv", "av1_qsv"}
                              : vendor == 0x1002 ? std::vector<std::string>{"h264_amf", "hevc_amf"}
                                                 : std::vector<std::string>{"h264_nvenc", "hevc_nvenc"};
        for (const auto& name : encoders)
            for (const bool hardwareDecode : {false, true}) {
                SCOPED_TRACE(devices[index] + " " + name + (hardwareDecode ? " GPU decode" : " CPU decode"));
                const auto output = tempDir / std::format("{}-{}-{}.mkv", index, name, hardwareDecode);
                auto settings = makeVideoSettings(input.string());
                settings.useHwDecoder = hardwareDecode;
                settings.useHwEncoder = true;
                settings.watermarkInterval = 7;
                settings.encodeOptions = "-c:v " + name + " -g 30 -b:v 8M";
                settings.encodeOutputPath = output.string();
                auto video = initVideo(settings);
                ASSERT_EQ(embedVideo(video.get()), 100);
                ASSERT_TRUE(video->openclVideoOutput);
                ASSERT_EQ(video->outputEncoderCtx->pix_fmt, vendor == 0x8086 ? AV_PIX_FMT_QSV : AV_PIX_FMT_D3D11);
                video.reset();
                EXPECT_EQ(firstVideoLuma(output).second, AVCOL_TRC_BT709);
                settings.videoFile = output.string();
                settings.useHwEncoder = false;
                settings.useHwDecoder = false;
                auto detection = initVideo(settings);
                int frames = 0;
                auto correlations = capturedCorrelations(detection.get(), frames);
                EXPECT_EQ(frames, 100);
                ASSERT_EQ(correlations.size(), 15);
                std::sort(correlations.begin(), correlations.end());
                EXPECT_GT(correlations[correlations.size() / 2], 0.5f);
            }
    }
}

TEST_F(WatermarkTest, HardwareEncoderDefaultsConvertTenBitAndHdrEvenOnSkippedFrames) {
    session.reset();
    const auto devices = getAvailableDevices();
    for (const auto transfer : {AVCOL_TRC_BT709, AVCOL_TRC_SMPTE2084}) {
        const auto input = tempDir / std::format("encode-tenbit-{}.mkv", static_cast<int>(transfer));
        writeVideoFixture(input, true, transfer, true, "libx265");
        for (size_t index = 0; index < devices.size(); ++index) {
            ASSERT_TRUE(initializeEnvironment(static_cast<int>(index)));
            auto& manager = OclQueueManager::getInstance();
            if (!manager.getVideoInterop())
                continue;
            const auto vendor = manager.getDevice().getInfo<CL_DEVICE_VENDOR_ID>();
            if (vendor != 0x8086 && vendor != 0x1002 && vendor != 0x10de)
                continue;
            SCOPED_TRACE(devices[index] + " transfer " + std::to_string(transfer));
            auto settings = makeVideoSettings(input.string());
            settings.useHwDecoder = settings.useHwEncoder = true;
            settings.watermarkInterval = 7;
            settings.encodeOptions.clear();
            settings.encodeOutputPath = (tempDir / std::format("encoded-{}-{}.mkv", index, static_cast<int>(transfer))).string();
            auto video = initVideo(settings);
            ASSERT_EQ(embedVideo(video.get()), 100);
            ASSERT_TRUE(video->openclVideoOutput);
            const auto* encoder = video->outputEncoderCtx.get();
            if (vendor == 0x10de) {
                EXPECT_STREQ(encoder->codec->name, "hevc_nvenc");
                EXPECT_EQ(encoder->pix_fmt, AV_PIX_FMT_D3D11);
            } else if (vendor == 0x8086) {
                EXPECT_STREQ(encoder->codec->name, "hevc_qsv");
                EXPECT_EQ(encoder->flags & AV_CODEC_FLAG_QSCALE, 0);
                EXPECT_EQ(encoder->global_quality, 20);
                EXPECT_EQ(encoder->max_b_frames, -1);
            } else {
                EXPECT_STREQ(encoder->codec->name, "hevc_amf");
                EXPECT_EQ(encoder->gop_size, 120);
                int64_t qpI = 0, qpP = 0, quality = 0;
                ASSERT_GE(av_opt_get_int(encoder->priv_data, "qp_i", 0, &qpI), 0);
                ASSERT_GE(av_opt_get_int(encoder->priv_data, "qp_p", 0, &qpP), 0);
                ASSERT_GE(av_opt_get_int(encoder->priv_data, "quality", 0, &quality), 0);
                EXPECT_EQ(qpI, 22);
                EXPECT_EQ(qpP, 22);
                EXPECT_EQ(quality, 5); // AMF balanced preset
            }
            video.reset();
            EXPECT_EQ(firstVideoLuma(settings.encodeOutputPath).second, AVCOL_TRC_BT709);
            settings.videoFile = settings.encodeOutputPath;
            settings.useHwEncoder = settings.useHwDecoder = false;
            auto detection = initVideo(settings);
            int frames = 0;
            const auto correlations = capturedCorrelations(detection.get(), frames);
            EXPECT_EQ(frames, 100);
            EXPECT_EQ(correlations.size(), 15);
        }
    }
}

TEST_F(WatermarkTest, HardwareEncoderCannotSilentlyUseAnotherGpuOrOverwriteOutputOnFailure) {
    session.reset();
    const auto output = tempDir / "existing.mkv";
    const std::string sentinel = "preserve existing output";
    {
        std::ofstream stream(output, std::ios::binary);
        stream << sentinel;
    }
    const auto devices = getAvailableDevices();
    for (size_t index = 0; index < devices.size(); ++index) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(index)));
        const auto vendor = OclQueueManager::getInstance().getDevice().getInfo<CL_DEVICE_VENDOR_ID>();
        if (vendor != 0x8086 && vendor != 0x1002 && vendor != 0x10de)
            continue;
        auto settings = makeVideoSettings(shortVideoFixture().string());
        settings.useHwEncoder = true;
        settings.encodeOutputPath = output.string();
        settings.encodeOptions = vendor == 0x8086 ? "-c:v hevc_amf" : "-c:v hevc_qsv";
        auto video = initVideo(settings);
        EXPECT_THROW(embedVideo(video.get()), std::runtime_error);
        video.reset();
        const auto bytes = readBytes(output);
        EXPECT_EQ(std::string(bytes.begin(), bytes.end()), sentinel);
        settings.encodeOptions = "-c:v h264_mf -hw_encoding 0";
        video = initVideo(settings);
        EXPECT_THROW(embedVideo(video.get()), std::runtime_error);
    }
}

TEST(OpenCLVideoTest, CopiesNv12PlanesWithoutChangingTheSourceSurface) {
    using namespace video_utils;
    const auto devices = getAvailableDevices();
    size_t checked = 0;
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex)));
        auto& manager = OclQueueManager::getInstance();
        const auto& interop = manager.getVideoInterop();
        if (!interop)
            continue;
        SCOPED_TRACE(devices[deviceIndex]);
        constexpr int width = 322, height = 182;
        constexpr size_t lumaBytes = width * height;
        AVBufferRefPtr device(interop->createDevice());
        ASSERT_NE(device, nullptr);
        AVBufferRefPtr frames(av_hwframe_ctx_alloc(device.get()));
        ASSERT_NE(frames, nullptr);
        auto* context = reinterpret_cast<AVHWFramesContext*>(frames->data);
        context->format = AV_PIX_FMT_D3D11;
        context->sw_format = AV_PIX_FMT_NV12;
        context->width = width;
        context->height = height;
        context->initial_pool_size = 2;
        ASSERT_GE(av_hwframe_ctx_init(frames.get()), 0);
        AVFramePtr hardware(av_frame_alloc()), source(av_frame_alloc()), readback(av_frame_alloc());
        ASSERT_GE(av_hwframe_get_buffer(frames.get(), hardware.get(), 0), 0);
        auto copy = interop->createFrame(hardware.get(), manager.getQueueRaw());
        source->format = AV_PIX_FMT_NV12;
        source->width = width;
        source->height = height;
        ASSERT_GE(av_frame_get_buffer(source.get(), 32), 0);
        for (int generation = 0; generation < 3; ++generation) {
            std::vector<uint8_t> expected(lumaBytes * 3 / 2);
            for (int row = 0; row < height; ++row)
                for (int col = 0; col < width; ++col) {
                    const uint8_t value = static_cast<uint8_t>(row * 7 + col * 3 + generation * 17);
                    source->data[0][row * source->linesize[0] + col] = value;
                    expected[row * width + col] = value;
                }
            for (int row = 0; row < height / 2; ++row)
                for (int col = 0; col < width / 2; ++col) {
                    const uint8_t u = static_cast<uint8_t>(row * 3 + col * 11 + generation * 19);
                    const uint8_t v = static_cast<uint8_t>(row * 13 + col * 5 + generation * 23);
                    source->data[1][row * source->linesize[1] + col * 2] = u;
                    source->data[1][row * source->linesize[1] + col * 2 + 1] = v;
                    expected[lumaBytes + row * (width / 2) + col] = u;
                    expected[lumaBytes + lumaBytes / 4 + row * (width / 2) + col] = v;
                }
            ASSERT_GE(av_hwframe_transfer_data(hardware.get(), source.get(), 0), 0);
            std::vector<uint8_t> actual(expected.size());
            manager.getQueue().enqueueReadBuffer(copy->copyFrom(hardware.get()), CL_TRUE, 0, actual.size(), actual.data());
            EXPECT_EQ(actual, expected);
            av_frame_unref(readback.get());
            ASSERT_GE(av_hwframe_transfer_data(readback.get(), hardware.get(), 0), 0);
            for (int plane = 0; plane < 2; ++plane)
                for (int row = 0; row < (plane == 0 ? height : height / 2); ++row)
                    ASSERT_EQ(std::memcmp(source->data[plane] + row * source->linesize[plane], readback->data[plane] + row * readback->linesize[plane], width), 0);
        }
        ++checked;
    }
    if (checked == 0)
        GTEST_SKIP() << "No OpenCL D3D11-sharing GPU is available";
}

TEST(OpenCLVideoTest, StagedFramesKeepTheirContentAndOrder) {
    using namespace video_utils;
    const auto devices = getAvailableDevices();
    size_t checked = 0;
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex)));
        auto& manager = OclQueueManager::getInstance();
        const auto& interop = manager.getVideoInterop();
        if (!interop)
            continue;
        SCOPED_TRACE(devices[deviceIndex]);
        constexpr int width = 322, height = 182, framesHeld = 3;
        constexpr size_t lumaBytes = width * height;
        AVBufferRefPtr device(interop->createDevice());
        AVBufferRefPtr frames(av_hwframe_ctx_alloc(device.get()));
        ASSERT_NE(frames, nullptr);
        auto* context = reinterpret_cast<AVHWFramesContext*>(frames->data);
        context->format = AV_PIX_FMT_D3D11;
        context->sw_format = AV_PIX_FMT_NV12;
        context->width = width;
        context->height = height;
        context->initial_pool_size = framesHeld;
        // decoder surfaces, like the frames a D3D11 decoder stages
        static_cast<AVD3D11VAFramesContext*>(context->hwctx)->BindFlags = D3D11_BIND_DECODER;
        ASSERT_GE(av_hwframe_ctx_init(frames.get()), 0);
        AVFramePtr source(av_frame_alloc());
        source->format = AV_PIX_FMT_NV12;
        source->width = width;
        source->height = height;
        ASSERT_GE(av_frame_get_buffer(source.get(), 32), 0);
        const auto upload = [&](AVFrame* hardware, const int generation) {
            for (int plane = 0; plane < 2; ++plane)
                for (int row = 0; row < (plane == 0 ? height : height / 2); ++row)
                    for (int col = 0; col < width; ++col)
                        source->data[plane][row * source->linesize[plane] + col] = static_cast<uint8_t>(row * 5 + col * 3 + plane * 41 + generation * 29);
            ASSERT_GE(av_hwframe_transfer_data(hardware, source.get(), 0), 0);
        };
        const auto expected = [&](const int generation) {
            std::vector<uint8_t> packed(lumaBytes * 3 / 2);
            for (int row = 0; row < height; ++row)
                for (int col = 0; col < width; ++col)
                    packed[row * width + col] = static_cast<uint8_t>(row * 5 + col * 3 + generation * 29);
            for (int row = 0; row < height / 2; ++row)
                for (int col = 0; col < width; ++col)
                    packed[lumaBytes + (col % 2) * lumaBytes / 4 + row * (width / 2) + col / 2] = static_cast<uint8_t>(row * 5 + col * 3 + 41 + generation * 29);
            return packed;
        };
        std::array<AVFramePtr, framesHeld> hardware;
        for (int index = 0; index < framesHeld; ++index) {
            hardware[index].reset(av_frame_alloc());
            ASSERT_GE(av_hwframe_get_buffer(frames.get(), hardware[index].get(), 0), 0);
            upload(hardware[index].get(), index);
        }
        auto copy = interop->createFrame(hardware[0].get(), manager.getQueueRaw());
        for (const auto& frame : hardware)
            copy->stage(frame.get());
        // staging copied the surfaces: overwriting them afterwards does not change the queued frames
        for (int index = 0; index < framesHeld; ++index)
            upload(hardware[index].get(), index + framesHeld);
        EXPECT_THROW(copy->copyFrom(hardware[1].get()), std::logic_error);
        for (int index = 0; index < framesHeld; ++index) {
            std::vector<uint8_t> actual(lumaBytes * 3 / 2);
            manager.getQueue().enqueueReadBuffer(copy->copyFrom(hardware[index].get()), CL_TRUE, 0, actual.size(), actual.data());
            EXPECT_EQ(actual, expected(index)) << "frame " << index;
        }
        // without staging, copyFrom copies the current surface
        std::vector<uint8_t> actual(lumaBytes * 3 / 2);
        manager.getQueue().enqueueReadBuffer(copy->copyFrom(hardware[1].get()), CL_TRUE, 0, actual.size(), actual.data());
        EXPECT_EQ(actual, expected(1 + framesHeld));
        ++checked;
    }
    if (checked == 0)
        GTEST_SKIP() << "No OpenCL D3D11-sharing GPU is available";
}

TEST(OpenCLVideoTest, ConvertsP010PlanesWithoutChangingTheSourceSurface) {
    using namespace video_utils;
    size_t checked = 0;
    const auto devices = getAvailableDevices();
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex)));
        auto& manager = OclQueueManager::getInstance();
        const auto& interop = manager.getVideoInterop();
        if (!interop)
            continue;
        SCOPED_TRACE(devices[deviceIndex]);
        constexpr int width = 322, height = 182, allocationWidth = 352, allocationHeight = 192;
        constexpr size_t lumaBytes = width * height;
        AVBufferRefPtr device(interop->createDevice());
        ASSERT_NE(device, nullptr);
        AVBufferRefPtr frames(av_hwframe_ctx_alloc(device.get()));
        auto* context = reinterpret_cast<AVHWFramesContext*>(frames->data);
        context->format = AV_PIX_FMT_D3D11;
        context->sw_format = AV_PIX_FMT_P010;
        context->width = allocationWidth;
        context->height = allocationHeight;
        context->initial_pool_size = 2;
        static_cast<AVD3D11VAFramesContext*>(context->hwctx)->BindFlags = D3D11_BIND_DECODER;
        if (av_hwframe_ctx_init(frames.get()) < 0)
            continue;
        AVFramePtr firstSlice(av_frame_alloc()), hardware(av_frame_alloc()), source(av_frame_alloc()), readback(av_frame_alloc());
        ASSERT_GE(av_hwframe_get_buffer(frames.get(), firstSlice.get(), 0), 0);
        ASSERT_GE(av_hwframe_get_buffer(frames.get(), hardware.get(), 0), 0);
        source->format = AV_PIX_FMT_P010;
        source->width = allocationWidth;
        source->height = allocationHeight;
        ASSERT_GE(av_frame_get_buffer(source.get(), 32), 0);
        hardware->width = width;
        hardware->height = height;
        auto copy = interop->createFrame(hardware.get(), manager.getQueueRaw());
        auto rawCopy = interop->createFrame(hardware.get(), manager.getQueueRaw(), true);
        for (const auto matrix : {AVCOL_SPC_BT709, AVCOL_SPC_SMPTE170M, AVCOL_SPC_BT2020_NCL}) {
            for (const bool fullRange : {false, true}) {
                SCOPED_TRACE(std::format("matrix={} full={}", static_cast<int>(matrix), fullRange));
                for (int generation = 0; generation < 3; ++generation) {
                    for (int plane = 0; plane < 2; ++plane)
                        for (int row = 0; row < (plane == 0 ? allocationHeight : allocationHeight / 2); ++row)
                            for (int col = 0; col < allocationWidth; ++col) {
                                const int value = fullRange ? (row * 17 + col * 13 + generation * 73) % 1024 : 64 + (row * 17 + col * 13 + generation * 73) % (plane == 0 ? 877 : 897);
                                reinterpret_cast<uint16_t*>(source->data[plane] + row * source->linesize[plane])[col] = static_cast<uint16_t>(value << 6);
                            }
                    hardware->width = allocationWidth;
                    hardware->height = allocationHeight;
                    ASSERT_GE(av_hwframe_transfer_data(hardware.get(), source.get(), 0), 0);
                    hardware->width = width;
                    hardware->height = height;
                    hardware->colorspace = matrix;
                    hardware->color_range = fullRange ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
                    hardware->color_trc = AVCOL_TRC_BT709;
                    std::vector<uint8_t> actual(lumaBytes * 3 / 2);
                    manager.getQueue().enqueueReadBuffer(copy->copyFrom(hardware.get()), CL_TRUE, 0, actual.size(), actual.data());
                    std::vector<uint16_t> raw(lumaBytes * 3 / 2);
                    manager.getQueue().enqueueReadBuffer(rawCopy->copyFrom(hardware.get()), CL_TRUE, 0, raw.size() * sizeof(uint16_t), raw.data());
                    std::array<int, 3> maximumError{};
                    for (int plane = 0; plane < 3; ++plane) {
                        const int planeWidth = plane == 0 ? width : width / 2;
                        const int planeHeight = plane == 0 ? height : height / 2;
                        const size_t offset = plane == 0 ? 0 : lumaBytes + (plane - 1) * lumaBytes / 4;
                        for (int row = 0; row < planeHeight; ++row)
                            for (int col = 0; col < planeWidth; ++col) {
                                const auto* line = reinterpret_cast<const uint16_t*>(source->data[plane == 0 ? 0 : 1] + row * source->linesize[plane == 0 ? 0 : 1]);
                                const int input = line[plane == 0 ? col : col * 2 + plane - 1] >> 6;
                                ASSERT_EQ(raw[offset + row * planeWidth + col], line[plane == 0 ? col : col * 2 + plane - 1]);
                                const int expected = std::min(255, (input + 2) / 4);
                                maximumError[plane] = std::max(maximumError[plane], std::abs(static_cast<int>(actual[offset + row * planeWidth + col]) - expected));
                            }
                        EXPECT_EQ(maximumError[plane], 0) << "plane " << plane;
                    }
                    hardware->width = allocationWidth;
                    hardware->height = allocationHeight;
                    av_frame_unref(readback.get());
                    ASSERT_GE(av_hwframe_transfer_data(readback.get(), hardware.get(), 0), 0);
                    for (int plane = 0; plane < 2; ++plane)
                        for (int row = 0; row < (plane == 0 ? allocationHeight : allocationHeight / 2); ++row)
                            ASSERT_EQ(std::memcmp(source->data[plane] + row * source->linesize[plane], readback->data[plane] + row * readback->linesize[plane], allocationWidth * 2), 0);
                    ++checked;
                }
            }
        }
    }
    if (checked == 0)
        GTEST_SKIP() << "No OpenCL D3D11-sharing GPU supports P010 input";
}

TEST_F(WatermarkTest, OpenCLHardwareVideoDecodeEmbedsAndDetectsWithCpuFallback) {
    session.reset();
    const auto input = tempDir / "h264.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true, "libx264");
    const auto devices = getAvailableDevices();
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex)));
        SCOPED_TRACE(devices[deviceIndex]);
        auto settings = makeVideoSettings(input.string());
        settings.useHwDecoder = true;
        settings.watermarkInterval = 3;
        settings.encodeOptions = "-c:v ffv1";
        settings.encodeOutputPath = (tempDir / std::format("watermarked-{}.mkv", deviceIndex)).string();
        {
            auto session = initVideo(settings);
            if (OclQueueManager::getInstance().getVideoInterop())
                EXPECT_TRUE(session->useHwDecoder);
            else
                EXPECT_FALSE(session->useHwDecoder);
            ASSERT_EQ(embedVideo(session.get()), 100);
        }
        settings.videoFile = settings.encodeOutputPath;
        settings.encodeOutputPath.clear();
        auto detected = initVideo(settings);
        EXPECT_FALSE(detected->useHwDecoder) << "FFV1 must fall back to software decoding";
        int frameCount = 0;
        const auto correlations = capturedCorrelations(detected.get(), frameCount);
        ASSERT_EQ(frameCount, 100);
        ASSERT_EQ(correlations.size(), 34U);
        auto sorted = correlations;
        std::sort(sorted.begin(), sorted.end());
        EXPECT_GT(sorted[sorted.size() / 2], 0.5f);
        detected.reset();
        settings.useHwDecoder = false;
        auto software = initVideo(settings);
        const auto baseline = capturedCorrelations(software.get(), frameCount);
        EXPECT_EQ(correlations, baseline);
        software.reset();
        settings.videoFile = input.string();
        settings.useHwDecoder = true;
        auto hardware = initVideo(settings);
        const auto hardwareCorrelations = capturedCorrelations(hardware.get(), frameCount);
        hardware.reset();
        settings.useHwDecoder = false;
        auto reference = initVideo(settings);
        const auto softwareCorrelations = capturedCorrelations(reference.get(), frameCount);
        ASSERT_EQ(hardwareCorrelations.size(), softwareCorrelations.size());
        for (size_t index = 0; index < hardwareCorrelations.size(); ++index)
            EXPECT_NEAR(hardwareCorrelations[index], softwareCorrelations[index], 1.0e-5f);
    }
}
TEST_F(WatermarkTest, OpenCLHardwareDecoderHandlesHevcAndAv1) {
    session.reset();
    for (const char* encoderName : {"libx265", "libsvtav1"}) {
        const auto input = tempDir / (std::string(encoderName) + ".mkv");
        writeVideoFixture(input, false, AVCOL_TRC_BT709, true, encoderName);
        const auto devices = getAvailableDevices();
        for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
            ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex)));
            SCOPED_TRACE(std::string(encoderName) + " on " + devices[deviceIndex]);
            auto settings = makeVideoSettings(input.string());
            settings.useHwDecoder = true;
            settings.watermarkInterval = 10;
            auto hardware = initVideo(settings);
            if (hardware->useHwDecoder)
                EXPECT_EQ(hardware->inputDecoderCtx->pix_fmt, AV_PIX_FMT_D3D11);
            int hardwareFrames = 0;
            const auto actual = capturedCorrelations(hardware.get(), hardwareFrames);
            hardware.reset();
            settings.useHwDecoder = false;
            auto software = initVideo(settings);
            int softwareFrames = 0;
            const auto expected = capturedCorrelations(software.get(), softwareFrames);
            EXPECT_EQ(hardwareFrames, 100);
            EXPECT_EQ(hardwareFrames, softwareFrames);
            ASSERT_EQ(actual.size(), expected.size());
            bool saved = false;
            for (size_t index = 0; index < actual.size(); ++index) {
                if (std::abs(actual[index] - expected[index]) > 1.0e-4f && !saved) {
                    const auto directory = fs::temp_directory_path() / ("watermarking-decode-correlation-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
                    fs::create_directories(directory);
                    fs::copy_file(input, directory / "input.mkv");
                    std::ofstream details(directory / "details.txt");
                    details << devices[deviceIndex] << '\n'
                            << OclQueueManager::getInstance().getDevice().getInfo<CL_DRIVER_VERSION>() << '\n'
                            << "Frame " << index * settings.watermarkInterval << "\nHardware " << std::setprecision(9) << actual[index] << "\nSoftware " << expected[index] << '\n';
                    ADD_FAILURE() << "Decode correlation mismatch; original bitstream retained at " << directory.string();
                    saved = true;
                }
                EXPECT_NEAR(actual[index], expected[index], 1.0e-4f);
            }
        }
    }
}

// check pixels before detection to isolate failures to decoder, copies or reductions
TEST_F(WatermarkTest, OpenCLAv1StagedLumaMatchesSoftwarePixelsAndDetectionIsRepeatable) {
    using namespace video_utils;
    session.reset();
    const auto input = tempDir / "av1-pixels.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true, "libsvtav1");
    const auto reference = decodeVideoPlanes(input);
    ASSERT_EQ(reference.frames.size(), 100);
    const auto devices = getAvailableDevices();
    int checked = 0;
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex)));
        SCOPED_TRACE(devices[deviceIndex]);
        auto settings = makeVideoSettings(input.string());
        settings.useHwDecoder = true;
        auto video = initVideo(settings);
        if (!video->useHwDecoder)
            continue;
        auto& manager = OclQueueManager::getInstance();
        ASSERT_GT(video->decodeLookahead, 0U);
        ImageBuffer luma(reference.height, reference.width, manager.getQueueRaw());
        std::deque<AVFramePtr> held;
        AVFramePtr frame(av_frame_alloc());
        AVPacketPtr packet(av_packet_alloc());
        size_t count = 0;
        bool saved = false;
        const auto consume = [&] {
            const auto& packed = video->openclVideoFrame->copyFrom(held.front().get());
            std::vector<uint8_t> pixels(static_cast<size_t>(reference.width) * reference.height);
            manager.getQueue().enqueueReadBuffer(packed, CL_TRUE, 0, pixels.size(), pixels.data());
            ASSERT_LT(count, reference.frames.size());
            const auto& expected = reference.frames[count][0];
            if (pixels != expected && !saved) {
                const auto directory = fs::temp_directory_path() / ("watermarking-av1-mismatch-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
                fs::create_directories(directory);
                fs::copy_file(input, directory / "input.mkv");
                const auto write = [&](const char* name, const std::vector<uint8_t>& data) {
                    std::ofstream stream(directory / name, std::ios::binary);
                    stream.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
                };
                write("software.y", expected);
                write("staged.y", pixels);
                AVFramePtr direct(av_frame_alloc());
                if (av_hwframe_transfer_data(direct.get(), held.front().get(), 0) >= 0) {
                    std::vector<uint8_t> decoded(pixels.size());
                    for (int y = 0; y < reference.height; ++y)
                        std::memcpy(decoded.data() + y * reference.width, direct->data[0] + y * direct->linesize[0], reference.width);
                    write("hardware.y", decoded);
                }
                std::ofstream details(directory / "details.txt");
                details << devices[deviceIndex] << '\n'
                        << manager.getDevice().getInfo<CL_DRIVER_VERSION>() << '\n'
                        << "Frame " << count << ", size " << reference.width << 'x' << reference.height << '\n';
                ADD_FAILURE() << "Decoded/staged AV1 luma differs from software. Artifacts: " << directory.string();
                saved = true;
            }
            EXPECT_TRUE(pixels == expected) << "frame " << count;
            cl_utils::launchPitchedToFloat(packed, luma.clBuffer(), reference.width, reference.height, reference.width, manager.getQueue());
            const float first = video->watermarkObj->detectWatermark(luma);
            const float second = video->watermarkObj->detectWatermark(luma);
            // AMD driver can change float partial by an ulp when D3D11 shares GPU
            EXPECT_NEAR(first, second, 1.0e-4f) << "Repeated detection on identical luma, frame " << count;
            ++count;
        };
        const auto receive = [&] {
            int status;
            while ((status = avcodec_receive_frame(video->inputDecoderCtx.get(), frame.get())) >= 0) {
                AVFramePtr owned(av_frame_clone(frame.get()));
                ASSERT_TRUE(owned);
                held.push_back(std::move(owned));
                if (held.size() > video->decodeLookahead) {
                    consume();
                    held.pop_front();
                }
                video->openclVideoFrame->stage(held.back().get(), true);
                av_frame_unref(frame.get());
            }
            EXPECT_TRUE(status == AVERROR(EAGAIN) || status == AVERROR_EOF);
        };
        while (av_read_frame(video->inputFormatCtx.get(), packet.get()) >= 0) {
            if (packet->stream_index == video->videoStreamIndex) {
                ASSERT_GE(avcodec_send_packet(video->inputDecoderCtx.get(), packet.get()), 0);
                receive();
            }
            av_packet_unref(packet.get());
        }
        ASSERT_GE(avcodec_send_packet(video->inputDecoderCtx.get(), nullptr), 0);
        receive();
        for (; !held.empty(); held.pop_front())
            consume();
        EXPECT_EQ(count, reference.frames.size());
        ++checked;
    }
    if (!checked)
        GTEST_SKIP() << "No AV1 D3D11/OpenCL decoder";
}

// unsupported devices retain frames through software fallback
TEST_F(WatermarkTest, OpenCLHardwareHdrToneMapsAllFramesAndPreservesDetectionIntervals) {
    session.reset();
    const auto input = tempDir / "hdr-main10.mkv";
    writeVideoFixture(input, true, AVCOL_TRC_SMPTE2084, true, "libx265");
    const auto devices = getAvailableDevices();
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex)));
        SCOPED_TRACE(devices[deviceIndex]);
        auto settings = makeVideoSettings(input.string());
        settings.useHwDecoder = true;
        settings.watermarkInterval = 3;
        settings.encodeOptions = "-c:v ffv1";
        settings.encodeOutputPath = (tempDir / std::format("sdr-{}.mkv", deviceIndex)).string();
        auto video = initVideo(settings);
        if (OclQueueManager::getInstance().getVideoInterop()) {
            EXPECT_TRUE(video->useHwDecoder);
            EXPECT_TRUE(video->isHdr);
        }
        EXPECT_THROW(detectVideo(video.get()), std::runtime_error);
        ASSERT_EQ(embedVideo(video.get()), 100);
        video.reset();
        video_utils::AVFramePtr pixels;
        const auto [sample, transfer] = firstVideoLuma(settings.encodeOutputPath, &pixels);
        EXPECT_EQ(transfer, AVCOL_TRC_BT709);
        EXPECT_EQ(pixels->color_primaries, AVCOL_PRI_BT709);
        EXPECT_EQ(pixels->colorspace, AVCOL_SPC_BT709);
        EXPECT_EQ(pixels->color_range, AVCOL_RANGE_MPEG);
        EXPECT_EQ(av_frame_get_side_data(pixels.get(), AV_FRAME_DATA_MASTERING_DISPLAY_METADATA), nullptr);
        EXPECT_EQ(av_frame_get_side_data(pixels.get(), AV_FRAME_DATA_CONTENT_LIGHT_LEVEL), nullptr);
        settings.videoFile = settings.encodeOutputPath;
        settings.encodeOutputPath.clear();
        auto detection = initVideo(settings);
        int frames = 0;
        auto correlations = capturedCorrelations(detection.get(), frames);
        EXPECT_EQ(frames, 100);
        ASSERT_EQ(correlations.size(), 34U);
        std::sort(correlations.begin(), correlations.end());
        EXPECT_GT(correlations[correlations.size() / 2], 0.5f);
    }
}

TEST_F(WatermarkTest, OpenCLUnsupportedHdrFormatsKeepSoftwareToneMapping) {
    session.reset();
    for (const auto transfer : {AVCOL_TRC_ARIB_STD_B67, AVCOL_TRC_SMPTE2084}) {
        const auto input = tempDir / std::format("hdr-fallback-{}.mkv", static_cast<int>(transfer));
        const auto range = transfer == AVCOL_TRC_SMPTE2084 ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
        writeVideoFixture(input, true, transfer, true, nullptr, AV_PIX_FMT_NONE, range, {}, false, {64, 36});
        auto settings = makeVideoSettings(input.string());
        settings.useHwDecoder = true;
        settings.encodeOptions = "-c:v ffv1";
        settings.encodeOutputPath = (tempDir / std::format("fallback-sdr-{}.mkv", static_cast<int>(transfer))).string();
        auto video = initVideo(settings);
        EXPECT_FALSE(video->useHwDecoder);
        EXPECT_FALSE(video->isHdr);
        ASSERT_EQ(embedVideo(video.get()), 100);
        video.reset();
        EXPECT_EQ(firstVideoLuma(settings.encodeOutputPath).second, AVCOL_TRC_BT709);
    }
}

TEST_F(WatermarkTest, OpenCLTenBitSdrConversionMatchesSoftwareOrFallsBack) {
    session.reset();
    for (const char* encoderName : {"libx265", "libsvtav1"}) {
        SCOPED_TRACE(encoderName);
        const auto input = tempDir / (std::string(encoderName) + "-main10.mkv");
        writeVideoFixture(input, true, AVCOL_TRC_BT709, true, encoderName);
        const auto devices = getAvailableDevices();
        for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
            ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex)));
            SCOPED_TRACE(devices[deviceIndex]);
            std::array<int, 2> samples{};
            for (const bool hardware : {false, true}) {
                const auto output = tempDir / std::format("sdr10-{}-{}.mkv", deviceIndex, hardware);
                auto settings = makeVideoSettings(input.string());
                settings.useHwDecoder = hardware;
                settings.encodeOptions = "-c:v ffv1";
                settings.encodeOutputPath = output.string();
                auto video = initVideo(settings);
                if (video->useHwDecoder)
                    EXPECT_EQ(video->decodedFormat, AV_PIX_FMT_P010);
                ASSERT_EQ(embedVideo(video.get()), 100);
                video.reset();
                const auto [sample, transfer] = firstVideoLuma(output);
                EXPECT_EQ(transfer, AVCOL_TRC_BT709);
                samples[hardware ? 1 : 0] = sample;
            }
            EXPECT_NEAR(samples[0], samples[1], 2);
        }
    }
}
#endif

#if defined(_USE_GPU_)
// GPU HDR tonemapping renders like the CPU chain (FFmpeg zscale + tonemap=mobius with BT.2020 desaturation): the frames that are not watermarked
// agree within the resampling and rounding differences of the two implementations
TEST_F(WatermarkTest, GpuHdrRenderingMatchesTheCpuChain) {
    session.reset();
    const auto input = tempDir / "hdr-agreement.mkv";
    writeVideoFixture(input, true, AVCOL_TRC_SMPTE2084, true, "libx265");
    const auto devices = getAvailableDevices();
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        SCOPED_TRACE(devices[deviceIndex]);
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex)));
        std::array<DecodedVideo, 2> outputs;
        bool gpuDecoded = true;
        for (const bool hardware : {false, true}) {
            auto settings = makeVideoSettings(input.string());
            settings.useHwDecoder = hardware;
            settings.watermarkInterval = 1000;
            settings.encodeOptions = "-c:v ffv1";
            settings.encodeOutputPath = (tempDir / std::format("hdr-agreement-{}-{}.mkv", deviceIndex, hardware)).string();
            auto video = initVideo(settings);
            gpuDecoded = !hardware || video->useHwDecoder;
            if (!gpuDecoded)
                break;
            // force reference session through FFmpeg CPU chain
            if (!hardware) {
                ASSERT_FALSE(video->useHwDecoder);
                video->isHdr = false;
            } else {
                ASSERT_TRUE(video->isHdr);
            }
            ASSERT_EQ(embedVideo(video.get()), 100);
            bool cpuTonemap = false;
            if (video->filterGraph)
                for (unsigned index = 0; index < video->filterGraph->nb_filters; ++index)
                    cpuTonemap |= std::string_view(video->filterGraph->filters[index]->filter->name) == "tonemap";
            ASSERT_EQ(cpuTonemap, !hardware) << "The reference must run FFmpeg tonemap; the GPU case must not";
            video.reset();
            outputs[hardware ? 1 : 0] = decodeVideoPlanes(settings.encodeOutputPath);
        }
        if (!gpuDecoded)
            continue;
        ASSERT_EQ(outputs[0].frames.size(), 100);
        ASSERT_EQ(outputs[1].frames.size(), 100);
        for (int plane = 0; plane < 3; ++plane) {
            int maximumError = 0;
            double totalError = 0.0;
            size_t samples = 0, beyondTwo = 0;
            for (size_t index = 1; index < outputs[0].frames.size(); ++index)
                for (size_t sample = 0; sample < outputs[0].frames[index][plane].size(); ++sample) {
                    const int error = std::abs(outputs[0].frames[index][plane][sample] - outputs[1].frames[index][plane][sample]);
                    maximumError = std::max(maximumError, error);
                    totalError += error;
                    beyondTwo += error > 2;
                    ++samples;
                }
            const double meanError = totalError / static_cast<double>(samples), beyondTwoShare = static_cast<double>(beyondTwo) / static_cast<double>(samples);
            std::cout << std::format("{} plane {}: max {}, mean {:.3f}, beyond 2: {} of {}\n", devices[deviceIndex], plane, maximumError, meanError, beyondTwo, samples);
            // measured on a real 4K HDR10 clip: mean below 0.5 and 0.3% beyond 2. Steep edges of colors outside the gamut differ most (approximated powers)
            EXPECT_LE(meanError, 0.2) << "plane " << plane;
            EXPECT_LE(beyondTwoShare, 1.0e-2) << "plane " << plane;
            EXPECT_LE(maximumError, 24) << "plane " << plane;
        }
    }
}

// CPU-decoded PQ HDR (FFV1) is uploaded and tonemapped by the GPU kernels: identical output to the same samples decoded in hardware (lossless HEVC)
TEST_F(WatermarkTest, GpuTonemapsCpuDecodedHdrLikeHardwareDecodedHdr) {
    session.reset();
    const auto hevc = tempDir / "hdr-lossless.mkv", ffv1 = tempDir / "hdr-ffv1.mkv";
    writeVideoFixture(hevc, true, AVCOL_TRC_SMPTE2084, true, "libx265", AV_PIX_FMT_NONE, AVCOL_RANGE_MPEG,
        {
            {"preset",      "ultrafast"         },
            {"x265-params", "lossless=1:pools=2"}
    });
    writeVideoFixture(ffv1, true, AVCOL_TRC_SMPTE2084, true);
    const auto devices = getAvailableDevices();
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        SCOPED_TRACE(devices[deviceIndex]);
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex)));
        std::array<DecodedVideo, 2> outputs;
        bool hardwareDecoded = true;
        for (const bool cpu : {false, true}) {
            auto settings = makeVideoSettings((cpu ? ffv1 : hevc).string());
            settings.useHwDecoder = true;
            settings.watermarkInterval = 7;
            settings.encodeOptions = "-c:v ffv1";
            settings.encodeOutputPath = (tempDir / std::format("hdr-gpu-{}-{}.mkv", deviceIndex, cpu)).string();
            auto video = initVideo(settings);
            EXPECT_TRUE(video->isHdr);
            if (cpu)
                EXPECT_FALSE(video->useHwDecoder);
            else
                hardwareDecoded = video->useHwDecoder;
            ASSERT_EQ(embedVideo(video.get()), 100);
            video.reset();
            outputs[cpu ? 1 : 0] = decodeVideoPlanes(settings.encodeOutputPath);
        }
        if (!hardwareDecoded)
            continue;
        ASSERT_EQ(outputs[0].frames.size(), 100);
        ASSERT_EQ(outputs[1].frames.size(), 100);
        for (size_t index = 0; index < outputs[0].frames.size(); ++index)
            for (int plane = 0; plane < 3; ++plane)
                EXPECT_TRUE(outputs[0].frames[index][plane] == outputs[1].frames[index][plane]) << "frame " << index << " plane " << plane;
    }
}

// GPU decoding keeps 4:2:2/4:4:4 chroma like CPU decoding (or falls back to it): exact chroma and skipped-frame luma with a lossless encoder
TEST_F(WatermarkTest, HardwareDecoderKeepsSdr422And444ChromaOrFallsBack) {
    session.reset();
    constexpr int interval = 10;
    const auto devices = getAvailableDevices();
    for (const auto format : {AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV444P10LE}) {
        const auto* descriptor = av_pix_fmt_desc_get(format);
        const bool deep = descriptor->comp[0].depth > 8;
        const auto input = tempDir / std::format("hevc-chroma-{}.mkv", static_cast<int>(format));
        writeVideoFixture(input, deep, AVCOL_TRC_BT709, true, "libx265", format, AVCOL_RANGE_MPEG,
            {
                {"preset",      "ultrafast"         },
                {"x265-params", "lossless=1:pools=2"}
        },
            true);
        for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
            SCOPED_TRACE(std::string(av_get_pix_fmt_name(format)) + " on " + devices[deviceIndex]);
            ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex)));
            for (const bool hardware : {false, true}) {
                SCOPED_TRACE(hardware ? "GPU decode" : "CPU decode");
                const auto output = tempDir / std::format("hevc-chroma-out-{}-{}-{}.mkv", static_cast<int>(format), deviceIndex, hardware);
                auto settings = makeVideoSettings(input.string());
                settings.useHwDecoder = hardware;
                settings.watermarkInterval = interval;
                settings.encodeOptions = "-c:v ffv1";
                settings.encodeOutputPath = output.string();
                auto video = initVideo(settings);
                if (!hardware)
                    ASSERT_FALSE(video->useHwDecoder);
                ASSERT_EQ(embedVideo(video.get()), 100);
                video.reset();
                EXPECT_EQ(firstVideoLuma(output).second, AVCOL_TRC_BT709);
                const auto decoded = decodeVideoPlanes(output);
                EXPECT_EQ(av_pix_fmt_desc_get(decoded.format)->log2_chroma_w, descriptor->log2_chroma_w);
                EXPECT_EQ(av_pix_fmt_desc_get(decoded.format)->log2_chroma_h, descriptor->log2_chroma_h);
                expectFixturePlanes(decoded, interval, deep ? 1 : 0);
            }
        }
    }
}
#endif

#if defined(_USE_CUDA_)
// exercise Blackwell's 4:2:2 surface layouts without requiring an NVDEC engine that can decode 4:2:2: NV12 for a 4:2:0 output, NV16 to keep the chroma
TEST(CudaVideoTest, Converts422SurfacesToNv12OrNv16OnTheGpu) {
    using namespace video_utils;
    ASSERT_TRUE(initializeEnvironment(0));
    AVBufferRef* rawDevice = nullptr;
    AVDictionary* options = nullptr;
    av_dict_set(&options, "current_ctx", "1", 0);
    const int status = av_hwdevice_ctx_create(&rawDevice, AV_HWDEVICE_TYPE_CUDA, "0", options, 0);
    av_dict_free(&options);
    AVBufferRefPtr device(rawDevice);
    ASSERT_GE(status, 0);
    for (const auto format : {AV_PIX_FMT_NV16, AV_PIX_FMT_P210LE, AV_PIX_FMT_P216LE}) {
        SCOPED_TRACE(av_get_pix_fmt_name(format));
        constexpr int width = 320, height = 180;
        const bool deep = format != AV_PIX_FMT_NV16;
        AVBufferRefPtr frames(av_hwframe_ctx_alloc(device.get()));
        ASSERT_TRUE(frames);
        auto* context = reinterpret_cast<AVHWFramesContext*>(frames->data);
        context->format = AV_PIX_FMT_CUDA;
        context->sw_format = format;
        context->width = width;
        context->height = height;
        ASSERT_GE(av_hwframe_ctx_init(frames.get()), 0);
        AVFramePtr source(av_frame_alloc()), hardware(av_frame_alloc()), converted(av_frame_alloc()), result(av_frame_alloc());
        ASSERT_TRUE(source && hardware && converted && result);
        source->format = format;
        source->width = width;
        source->height = height;
        ASSERT_GE(av_frame_get_buffer(source.get(), 32), 0);
        for (int plane = 0; plane < 2; ++plane)
            for (int row = 0; row < height; ++row)
                for (int col = 0; col < width; ++col) {
                    const int value = plane == 0 ? 64 + ((row + col) % 128) : (col % 2 == 0 ? 128 : 96);
                    auto* line = source->data[plane] + row * source->linesize[plane];
                    if (deep)
                        reinterpret_cast<uint16_t*>(line)[col] = static_cast<uint16_t>((value * 4 + col % 4) << 6);
                    else
                        line[col] = static_cast<uint8_t>(value);
                }
        ASSERT_GE(av_hwframe_get_buffer(frames.get(), hardware.get(), 0), 0);
        ASSERT_GE(av_hwframe_transfer_data(hardware.get(), source.get(), 0), 0);
        hardware->pts = 0;
        AVFormatContextPtr input(avformat_alloc_context());
        ASSERT_TRUE(input);
        auto* stream = avformat_new_stream(input.get(), nullptr);
        ASSERT_NE(stream, nullptr);
        stream->time_base = {1, 30};
        for (const auto [output, surface] : {
                 std::pair{AV_PIX_FMT_YUV420P, AV_PIX_FMT_NV12},
                 std::pair{AV_PIX_FMT_YUV422P, AV_PIX_FMT_NV16}
        }) {
            SCOPED_TRACE(av_get_pix_fmt_name(surface));
            VideoSession probe;
            probe.videoStream = stream;
            probe.dimensions = {height, width};
            probe.useHwDecoder = true;
            probe.decodedFormat = format;
            probe.outputFormat = output;
            probe.inputDecoderCtx.reset(avcodec_alloc_context3(nullptr));
            ASSERT_TRUE(probe.inputDecoderCtx);
            auto* decoder = probe.inputDecoderCtx.get();
            decoder->width = width;
            decoder->height = height;
            decoder->pix_fmt = AV_PIX_FMT_CUDA;
            decoder->sw_pix_fmt = format;
            decoder->sample_aspect_ratio = {1, 1};
            decoder->hw_frames_ctx = av_buffer_ref(frames.get());
            // an NV16 surface already is the 4:2:2 output layout
            if (format == surface) {
                EXPECT_FALSE(initFilterGraph(&probe));
                continue;
            }
            ASSERT_TRUE(initFilterGraph(&probe));
            av_frame_unref(converted.get());
            av_frame_unref(result.get());
            ASSERT_GE(av_buffersrc_add_frame_flags(probe.buffersrcCtx, hardware.get(), AV_BUFFERSRC_FLAG_KEEP_REF), 0);
            ASSERT_GE(av_buffersink_get_frame(probe.buffersinkCtx, converted.get()), 0);
            ASSERT_GE(av_hwframe_transfer_data(result.get(), converted.get(), 0), 0);
            ASSERT_EQ(result->format, surface);
            for (int plane = 0; plane < 2; ++plane) {
                int maximumError = 0;
                for (int row = 0; row < (plane == 0 || surface == AV_PIX_FMT_NV16 ? height : height / 2); ++row)
                    for (int col = 0; col < width; ++col) {
                        const int expected = plane == 0 ? 64 + ((row + col) % 128) : (col % 2 == 0 ? 128 : 96);
                        maximumError = std::max(maximumError, std::abs(static_cast<int>(result->data[plane][row * result->linesize[plane] + col]) - expected));
                    }
                EXPECT_LE(maximumError, 1) << "plane " << plane;
            }
        }
    }
}

#endif

#if defined(_USE_GPU_)
TEST_F(WatermarkTest, HardwareDecoderRejectsLosslessH264EvenWith420PixelsOrAnIntraProfile) {
    session.reset();
    const auto devices = getAvailableDevices();
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex)));
        SCOPED_TRACE(devices[deviceIndex]);
        for (const bool intra : {false, true}) {
            const auto input = tempDir / std::format("h264-lossless-{}.mkv", intra);
            writeVideoFixture(input, false, AVCOL_TRC_BT709, true, "libx264", intra ? AV_PIX_FMT_YUV444P : AV_PIX_FMT_YUV420P, AVCOL_RANGE_MPEG,
                {
                    {"qp", "0"               },
                    {"g",  intra ? "1" : "30"}
            });
            auto settings = makeVideoSettings(input.string());
            settings.useHwDecoder = true;
            settings.watermarkInterval = 10;
            auto video = initVideo(settings);
            ASSERT_FALSE(video->useHwDecoder);
            EXPECT_EQ(video->videoStream->codecpar->profile & ~AV_PROFILE_H264_INTRA, AV_PROFILE_H264_HIGH_444_PREDICTIVE);
            int frames = 0;
            const auto correlations = capturedCorrelations(video.get(), frames);
            EXPECT_EQ(frames, 100);
            EXPECT_EQ(correlations.size(), 10);
        }
    }
}
#endif

#if defined(_USE_CUDA_)
TEST_F(WatermarkTest, CpuDecodedFramesReachNvencThroughCudaSurfaces) {
    // NVDEC misdecodes the High 4:4:4 Predictive profile of lossless H.264, these frames are decoded on the CPU
    const auto input = tempDir / "nvenc-cpu-decode.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true, "libx264", AV_PIX_FMT_YUV420P, AVCOL_RANGE_MPEG,
        {
            {"qp", "0"}
    },
        true);
    auto settings = makeVideoSettings(input.string());
    settings.useHwDecoder = settings.useHwEncoder = true;
    settings.watermarkInterval = 7;
    settings.encodeOptions = "-c:v hevc_nvenc -tune lossless";
    settings.encodeOutputPath = (tempDir / "nvenc-cpu-decode-out.mkv").string();
    auto video = initVideo(settings);
    ASSERT_FALSE(video->useHwDecoder);
    ASSERT_EQ(embedVideo(video.get()), 100);
    EXPECT_EQ(video->outputEncoderCtx->pix_fmt, AV_PIX_FMT_CUDA);
    video.reset();
    // lossless NVENC keeps every chroma sample and the luma of the frames that are not watermarked
    const auto source = decodeVideoPlanes(input).frames, encoded = decodeVideoPlanes(settings.encodeOutputPath).frames;
    ASSERT_EQ(source.size(), 100);
    ASSERT_EQ(encoded.size(), 100);
    for (size_t index = 0; index < source.size(); ++index) {
        SCOPED_TRACE(std::format("frame {}", index));
        EXPECT_EQ(encoded[index][1], source[index][1]);
        EXPECT_EQ(encoded[index][2], source[index][2]);
        if (index % settings.watermarkInterval == 0)
            EXPECT_NE(encoded[index][0], source[index][0]);
        else
            EXPECT_EQ(encoded[index][0], source[index][0]);
    }
    settings.videoFile = settings.encodeOutputPath;
    settings.useHwEncoder = false;
    auto detection = initVideo(settings);
    int frames = 0;
    auto correlations = capturedCorrelations(detection.get(), frames);
    EXPECT_EQ(frames, 100);
    ASSERT_EQ(correlations.size(), 15);
    std::sort(correlations.begin(), correlations.end());
    EXPECT_GT(correlations[correlations.size() / 2], 0.5f);
}
#endif

// software encoders keep the SDR chroma resolution: 8-bit and 10-bit sources give exact 8-bit chroma (the 10-bit fixture samples are multiples of 4),
// skipped frames keep their luma, the range survives and detection reads the 4:2:2/4:4:4 luma without converting it
TEST_F(WatermarkTest, SoftwareEncodersKeepSdrChromaResolution) {
    constexpr int interval = 7;
    for (const auto format : {AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV444P10LE})
        for (const auto range : {AVCOL_RANGE_MPEG, AVCOL_RANGE_JPEG}) {
            const auto* descriptor = av_pix_fmt_desc_get(format);
            const bool deep = descriptor->comp[0].depth > 8;
            SCOPED_TRACE(std::format("{} {}", av_get_pix_fmt_name(format), av_color_range_name(range)));
            const auto input = tempDir / std::format("chroma-{}-{}.mkv", static_cast<int>(format), static_cast<int>(range));
            const auto output = tempDir / std::format("chroma-out-{}-{}.mkv", static_cast<int>(format), static_cast<int>(range));
            writeVideoFixture(input, deep, AVCOL_TRC_BT709, true, nullptr, format, range, {}, true);
            auto settings = makeVideoSettings(input.string());
            settings.watermarkInterval = interval;
            settings.encodeOptions = "-c:v ffv1";
            settings.encodeOutputPath = output.string();
            auto video = initVideo(settings);
            ASSERT_EQ(embedVideo(video.get()), 100);
            video.reset();
            const auto decoded = decodeVideoPlanes(output);
            EXPECT_EQ(av_pix_fmt_desc_get(decoded.format)->log2_chroma_w, descriptor->log2_chroma_w);
            EXPECT_EQ(av_pix_fmt_desc_get(decoded.format)->log2_chroma_h, descriptor->log2_chroma_h);
            EXPECT_EQ(decoded.range, range);
            expectFixturePlanes(decoded, interval, deep ? 1 : 0);
            settings.videoFile = output.string();
            auto detection = initVideo(settings);
            int frames = 0;
            auto correlations = capturedCorrelations(detection.get(), frames);
            EXPECT_EQ(frames, 100);
            ASSERT_EQ(correlations.size(), 15);
            std::sort(correlations.begin(), correlations.end());
            EXPECT_GT(correlations[correlations.size() / 2], 0.5f);
        }
}

// an encoder that cannot keep the chroma resolution gets 4:2:0 and the conversion is reported
TEST_F(WatermarkTest, EncodersWithoutTheSourceChromaReportTheConversion) {
    const auto input = tempDir / "chroma-444.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true, nullptr, AV_PIX_FMT_YUV444P, AVCOL_RANGE_MPEG, {}, true);
    auto settings = makeVideoSettings(input.string());
    settings.watermarkInterval = 50;
    settings.encodeOptions = "-c:v libsvtav1 -preset 12";
    settings.encodeOutputPath = (tempDir / "chroma-444-av1.mkv").string();
    auto video = initVideo(settings);
    testing::internal::CaptureStdout();
    const int frames = embedVideo(video.get());
    const std::string log = testing::internal::GetCapturedStdout();
    EXPECT_EQ(frames, 100);
    EXPECT_NE(log.find("Encoder 'libsvtav1' cannot keep this chroma resolution: the source chroma (yuv444p) is converted to yuv420p."), std::string::npos) << log;
    video.reset();
    EXPECT_EQ(decodeVideoPlanes(settings.encodeOutputPath).format, AV_PIX_FMT_YUV420P);
}

// odd dimensions need an output format without subsampling in that direction, detection reads only luma and accepts them
TEST_F(WatermarkTest, OddDimensionsNeedAMatchingChromaLayout) {
    constexpr int interval = 7;
    for (const auto format : {AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV420P}) {
        SCOPED_TRACE(av_get_pix_fmt_name(format));
        const auto input = tempDir / std::format("odd-{}.mkv", static_cast<int>(format));
        const auto output = tempDir / std::format("odd-out-{}.mkv", static_cast<int>(format));
        writeVideoFixture(input, false, AVCOL_TRC_BT709, true, nullptr, format, AVCOL_RANGE_MPEG, {}, true, {321, 181});
        auto settings = makeVideoSettings(input.string());
        settings.watermarkInterval = interval;
        settings.encodeOptions = "-c:v ffv1";
        settings.encodeOutputPath = output.string();
        auto video = initVideo(settings);
        if (format == AV_PIX_FMT_YUV420P) {
            EXPECT_THROW(embedVideo(video.get()), std::runtime_error);
            EXPECT_FALSE(fs::exists(output));
        } else {
            ASSERT_EQ(embedVideo(video.get()), 100);
            video.reset();
            const auto decoded = decodeVideoPlanes(output);
            EXPECT_EQ(decoded.format, AV_PIX_FMT_YUV444P);
            EXPECT_EQ(decoded.width, 321);
            EXPECT_EQ(decoded.height, 181);
            expectFixturePlanes(decoded, interval);
        }
        settings.encodeOutputPath.clear();
        auto detection = initVideo(settings);
        int frames = 0;
        const auto correlations = capturedCorrelations(detection.get(), frames);
        EXPECT_EQ(frames, 100);
        EXPECT_EQ(correlations.size(), 15);
    }
}

#if defined(_USE_GPU_)
// 4:2:2 and 4:4:4 sources with the default hardware encoder: NVENC CUDA surfaces keep the chroma when the GPU encodes it (a failed open retries with 4:2:0),
// d3D11/QSV tries YUY2/AYUV surfaces, every required conversion is reported
TEST_F(WatermarkTest, HardwareEncodingKeepsOrReportsTheChroma) {
    session.reset();
    const auto devices = getAvailableDevices();
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex)));
        SCOPED_TRACE(devices[deviceIndex]);
        for (const auto format : {AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P10LE, AV_PIX_FMT_YUV422P10LE}) {
            SCOPED_TRACE(av_get_pix_fmt_name(format));
            const auto input = tempDir / std::format("hardware-{}.mkv", static_cast<int>(format));
            writeVideoFixture(input, av_pix_fmt_desc_get(format)->comp[0].depth > 8, AVCOL_TRC_BT709, true, nullptr, format, AVCOL_RANGE_MPEG, {}, true);
            auto settings = makeVideoSettings(input.string());
            settings.useHwEncoder = true;
            settings.watermarkInterval = 7;
            settings.encodeOptions.clear();
            settings.encodeOutputPath = (tempDir / std::format("hardware-{}-out.mkv", static_cast<int>(format))).string();
            auto video = initVideo(settings);
            testing::internal::CaptureStdout();
            const int frames = embedVideo(video.get());
            const std::string log = testing::internal::GetCapturedStdout();
            EXPECT_EQ(frames, 100);
            const AVPixelFormat output = video->outputFormat;
            video.reset();
            EXPECT_EQ(decodeVideoPlanes(settings.encodeOutputPath).format, output);
            if (output == AV_PIX_FMT_YUV420P)
                EXPECT_NE(log.find(std::format(": the source chroma ({}) is converted to yuv420p.", av_get_pix_fmt_name(format))), std::string::npos) << log;
            else
                EXPECT_EQ(output, av_pix_fmt_desc_get(format)->log2_chroma_w == 0 ? AV_PIX_FMT_YUV444P : AV_PIX_FMT_YUV422P);
        }
    }
}
#endif

#if defined(_USE_CUDA_)
// an encoder option that changes the bitstream format is reported from the encoded stream: NVENC -highbitdepth writes 10-bit HEVC from the 8-bit frames
TEST_F(WatermarkTest, EncodedFormatChangesAreReported) {
    const auto input = tempDir / "depth-source.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true, "libx264");
    for (const bool promoted : {true, false}) {
        auto settings = makeVideoSettings(input.string());
        settings.useHwEncoder = true;
        settings.watermarkInterval = 50;
        settings.encodeOptions = promoted ? "-c:v hevc_nvenc -highbitdepth 1" : "-c:v hevc_nvenc -profile:v main10";
        settings.encodeOutputPath = (tempDir / std::format("depth-{}.mkv", promoted)).string();
        auto video = initVideo(settings);
        testing::internal::CaptureStdout();
        const int frames = embedVideo(video.get());
        const std::string log = testing::internal::GetCapturedStdout();
        EXPECT_EQ(frames, 100);
        EXPECT_EQ(log.find("The encoded video is yuv420p10le while the watermarked frames are yuv420p") != std::string::npos, promoted) << log;
    }
}

// lossless NVENC from 4:4:4 CUDA surfaces keeps every chroma sample, from NVDEC (HEVC) and from CPU decoding (FFV1)
TEST_F(WatermarkTest, NvencKeeps444ChromaFromGpuAndCpuDecoding) {
    constexpr int interval = 7;
    for (const bool hevc : {true, false}) {
        SCOPED_TRACE(hevc ? "HEVC source" : "FFV1 source");
        const auto input = tempDir / (hevc ? "nvenc-444.mkv" : "nvenc-444-ffv1.mkv");
        if (hevc)
            writeVideoFixture(input, false, AVCOL_TRC_BT709, true, "libx265", AV_PIX_FMT_YUV444P, AVCOL_RANGE_MPEG,
                {
                    {"preset",      "ultrafast"         },
                    {"x265-params", "lossless=1:pools=2"}
            },
                true);
        else
            writeVideoFixture(input, false, AVCOL_TRC_BT709, true, nullptr, AV_PIX_FMT_YUV444P, AVCOL_RANGE_MPEG, {}, true);
        auto settings = makeVideoSettings(input.string());
        settings.useHwDecoder = settings.useHwEncoder = true;
        settings.watermarkInterval = interval;
        settings.encodeOptions = "-c:v hevc_nvenc -tune lossless";
        settings.encodeOutputPath = (tempDir / (hevc ? "nvenc-444-out.mkv" : "nvenc-444-ffv1-out.mkv")).string();
        auto video = initVideo(settings);
        if (!hevc)
            ASSERT_FALSE(video->useHwDecoder);
        ASSERT_EQ(embedVideo(video.get()), 100);
        if (video->outputFormat != AV_PIX_FMT_YUV444P)
            GTEST_SKIP() << "NVENC on this GPU does not encode HEVC 4:4:4";
        video.reset();
        const auto decoded = decodeVideoPlanes(settings.encodeOutputPath);
        EXPECT_EQ(decoded.format, AV_PIX_FMT_YUV444P);
        expectFixturePlanes(decoded, interval);
    }
}
#endif

// video embedding: covers the encoder/muxer setup, the filter graph, the encode
// thread and the frame conversion kernels
TEST_F(WatermarkTest, EmbedsIntoVideoAndDetectsFromTheEncodedFile) {
    const fs::path output = tempDir / "watermarked.mkv";
    VideoSettings embedSettings = makeVideoSettings(shortVideoFixture().string());
    embedSettings.encodeOutputPath = output.string();

    VideoHandle embedSession = initVideo(embedSettings);
    const int embeddedFrames = embedVideo(embedSession.get());
    embedSession.reset(); // close muxer to flush output before reading it back
    ASSERT_EQ(embeddedFrames, 100);
    ASSERT_TRUE(fs::exists(output));
    ASSERT_GT(fs::file_size(output), 0U);

    VideoSettings detectSettings = makeVideoSettings(output.string());
    VideoHandle detectSession = initVideo(detectSettings);
    int detectedFrames = 0;
    const std::vector<float> correlations = capturedCorrelations(detectSession.get(), detectedFrames);

    EXPECT_EQ(detectedFrames, embeddedFrames) << "the encoder must not add or drop frames";
    ASSERT_EQ(correlations.size(), static_cast<size_t>(detectedFrames));
    // flat/fade frames carry no watermark, check the clip by its median frame (hopefully not flat too)
    std::vector<float> sorted = correlations;
    std::sort(sorted.begin(), sorted.end());
    EXPECT_GT(sorted[sorted.size() / 2], 0.5f);
}

TEST_F(WatermarkTest, EmbedsOnlyOnTheRequestedVideoInterval) {
    const fs::path output = tempDir / "interval.mkv";
    VideoSettings embedSettings = makeVideoSettings(shortVideoFixture().string());
    embedSettings.watermarkInterval = 50;
    embedSettings.encodeOutputPath = output.string();

    VideoHandle embedSession = initVideo(embedSettings);
    const int embeddedFrames = embedVideo(embedSession.get());
    embedSession.reset();
    ASSERT_GT(embeddedFrames, 0);

    VideoSettings detectSettings = makeVideoSettings(output.string());
    detectSettings.watermarkInterval = 50;
    VideoHandle detectSession = initVideo(detectSettings);
    int detectedFrames = 0;
    const std::vector<float> correlations = capturedCorrelations(detectSession.get(), detectedFrames);

    // detection checks exactly the frames that were watermarked
    EXPECT_EQ(correlations.size(), static_cast<size_t>((detectedFrames + 49) / 50));
    std::vector<float> sorted = correlations;
    std::sort(sorted.begin(), sorted.end());
    EXPECT_GT(sorted[sorted.size() / 2], 0.5f);
}

TEST_F(WatermarkTest, DeinterlacesVideoBeforeEmbedding) {
    using video_utils::FieldOrder;
    session.reset();
    constexpr int interval = 7;
    struct Source {
        const char* encoder;
        FieldOrder order;
        bool hardwareDecoder;
    };
    std::vector<Source> sources{
        {"ffv1", FieldOrder::TopFirst,    false},
        {"ffv1", FieldOrder::BottomFirst, false}
    };
#if defined(_USE_OPENCL_)
    // NVDEC deinterlaces with its own filter, only OpenCL shares this rule on hardware surfaces
    sources.push_back({"libx264", FieldOrder::TopFirst, true});
    sources.push_back({"libx264", FieldOrder::BottomFirst, true});
#endif
    for (const auto& [encoder, order, hardwareDecoder] : sources) {
        const std::string name = std::format("{}-{}", encoder, order == FieldOrder::TopFirst ? "top" : "bottom");
        const auto input = tempDir / std::format("interlaced-{}.mkv", name);
        const bool ffv1 = std::string_view(encoder) == "ffv1";
        // older FFV1 levels do not store the field order
        writeVideoFixture(input, false, AVCOL_TRC_BT709, true, encoder, AV_PIX_FMT_NONE, AVCOL_RANGE_MPEG,
            {
                ffv1 ? std::pair{"level",  "3"        }
                  : std::pair{"preset", "ultrafast"}
        },
            true, {320, 180}, order);
        DecodedVideo expected = decodeVideoPlanes(input);
        ASSERT_TRUE(expected.interlaced);
        deinterlaceReference(expected, order);
        forEachBackendDevice([&](const std::string& device) {
            SCOPED_TRACE(name + " on " + device);
            auto settings = makeVideoSettings(input.string());
            settings.useHwDecoder = hardwareDecoder;
            settings.watermarkInterval = interval;
            settings.encodeOptions = "-c:v ffv1";
            settings.encodeOutputPath = (tempDir / "progressive.mkv").string();
            auto video = initVideo(settings);
            EXPECT_EQ(video->useHwDecoder, hardwareDecoder && sharesVideoSurfaces());
            testing::internal::CaptureStdout();
            const int frames = embedVideo(video.get());
            const std::string log = testing::internal::GetCapturedStdout();
            ASSERT_EQ(frames, 100);
            video.reset();
            EXPECT_NE(log.find("Interlaced frames detected"), std::string::npos) << log;
            const DecodedVideo output = decodeVideoPlanes(settings.encodeOutputPath);
            EXPECT_FALSE(output.interlaced);
            expectWatermarkedFrames(output, expected, interval);

            settings.videoFile = settings.encodeOutputPath;
            settings.encodeOutputPath.clear();
            auto detection = initVideo(settings);
            int detectedFrames = 0;
            auto correlations = capturedCorrelations(detection.get(), detectedFrames);
            ASSERT_EQ(correlations.size(), 15U);
            std::sort(correlations.begin(), correlations.end());
            EXPECT_GT(correlations[correlations.size() / 2], 0.5f);
        });
    }
}

// HEVC delivers single fields with the interlaced flag, rebuilding their rows would only blur them
TEST_F(WatermarkTest, HevcFieldPicturesAreNotDeinterlaced) {
    session.reset();
    constexpr int interval = 7;
    for (const AVPixelFormat format : {AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P}) {
        const std::string name = av_get_pix_fmt_name(format);
        const auto input = tempDir / ("fields-" + name + ".mkv");
        writeVideoFixture(input, false, AVCOL_TRC_BT709, true, "libx265", format, AVCOL_RANGE_MPEG,
            {
                {"preset",      "ultrafast"            },
                {"x265-params", "interlace=tff:pools=2"}
        },
            true);
        const DecodedVideo source = decodeVideoPlanes(input);
        ASSERT_TRUE(source.interlaced);
        forEachBackendDevice([&](const std::string& device) {
            SCOPED_TRACE(name + " on " + device);
            auto settings = makeVideoSettings(input.string());
            settings.useHwDecoder = sharesVideoSurfaces();
            settings.watermarkInterval = interval;
            settings.encodeOptions = "-c:v ffv1";
            settings.encodeOutputPath = (tempDir / "fields-out.mkv").string();
            ASSERT_EQ(embedVideo(initVideo(settings).get()), 100);
            expectWatermarkedFrames(decodeVideoPlanes(settings.encodeOutputPath), source, interval);
        });
    }
}

// cuvid ignores the discard flag of the packets, the hidden frames must not come back
TEST_F(WatermarkTest, FramesHiddenByAnMp4EditListStayHidden) {
    session.reset();
    constexpr int interval = 7, hiddenFrames = 13;
    const auto source = tempDir / "full.mkv", trimmed = tempDir / "trimmed.mp4";
    writeVideoFixture(source, false, AVCOL_TRC_BT709, true, "libx264", AV_PIX_FMT_NONE, AVCOL_RANGE_MPEG, {}, true);
    // negative times are written as an edit list, like a cut without re-encoding
    remuxVideo(source, trimmed, [](const int64_t frame) { return (frame - hiddenFrames) * 1000; });
    const DecodedVideo expected = decodeVideoPlanes(source);
    forEachBackendDevice([&](const std::string& device) {
        SCOPED_TRACE(device);
        auto settings = makeVideoSettings(trimmed.string());
        settings.useHwDecoder = sharesVideoSurfaces();
        settings.watermarkInterval = interval;
        settings.encodeOptions = "-c:v ffv1";
        settings.encodeOutputPath = (tempDir / "trimmed-out.mkv").string();
        ASSERT_EQ(embedVideo(initVideo(settings).get()), 100 - hiddenFrames);
        expectWatermarkedFrames(decodeVideoPlanes(settings.encodeOutputPath), expected, interval, hiddenFrames);
    });
}

// VP8 decoders report BT.601 for every file and NVDEC reports BT.709 for MPEG-4, the output tag must come from the source
TEST_F(WatermarkTest, ColorMatrixTagFollowsTheSourceStream) {
    session.reset();
    for (const auto& [encoder, transfer, matrix] : {
             std::tuple{"mpeg2video", AVCOL_TRC_UNSPECIFIED, AVCOL_SPC_UNSPECIFIED},
             std::tuple{"mpeg4",      AVCOL_TRC_UNSPECIFIED, AVCOL_SPC_UNSPECIFIED},
             std::tuple{"mpeg4",      AVCOL_TRC_UNSPECIFIED, AVCOL_SPC_SMPTE170M  },
             std::tuple{"mpeg4",      AVCOL_TRC_BT709,       AVCOL_SPC_BT709      },
             std::tuple{"libvpx",     AVCOL_TRC_BT709,       AVCOL_SPC_BT709      },
             std::tuple{"libvpx-vp9", AVCOL_TRC_BT709,       AVCOL_SPC_BT709      },
             std::tuple{"libx264",    AVCOL_TRC_BT709,       AVCOL_SPC_BT709      }
    }) {
        if (!avcodec_find_encoder_by_name(encoder))
            continue;
        const std::string name = std::format("{}-{}", encoder, av_color_space_name(matrix));
        const auto input = tempDir / ("tagged-" + name + ".mkv");
        writeVideoFixture(input, false, transfer, true, encoder, AV_PIX_FMT_NONE, AVCOL_RANGE_MPEG,
            {
                {"colorspace", av_color_space_name(matrix)}
        });
        ASSERT_EQ(decodeVideoPlanes(input).matrix, matrix);
        forEachBackendDevice([&](const std::string& device) {
            SCOPED_TRACE(name + " on " + device);
            auto settings = makeVideoSettings(input.string());
            settings.useHwDecoder = sharesVideoSurfaces();
            settings.watermarkInterval = 50;
            settings.encodeOptions = "-c:v libx264 -preset ultrafast";
            settings.encodeOutputPath = (tempDir / "tagged-out.mkv").string();
            ASSERT_EQ(embedVideo(initVideo(settings).get()), 100);
            EXPECT_EQ(decodeVideoPlanes(settings.encodeOutputPath).matrix, matrix);
        });
    }
}

#if defined(_USE_GPU_)
// QSV derives the dts from the nominal rate, the muxer repair then moved the presentation times
TEST_F(WatermarkTest, HardwareEncodersKeepVariableFrameTimes) {
    session.reset();
    const auto constant = tempDir / "constant.mkv", variable = tempDir / "variable.mkv";
    writeVideoFixture(constant, false, AVCOL_TRC_BT709, true);
    // gaps of 20, 20, 100 and 35 ms
    remuxVideo(constant, variable, [](const int64_t frame) { return ((frame / 4 * 175) + std::array<int64_t, 4>{0, 20, 40, 140}[frame % 4]) * 30; });
    const std::vector<int64_t> expected = presentationTimes(variable);
    ASSERT_EQ(expected.size(), 100U);
    ASSERT_EQ(expected[3], 140);
    forEachDevice([&](const std::string& device) {
        if (!sharesVideoSurfaces())
            return;
#if defined(_USE_OPENCL_)
        const auto vendor = OclQueueManager::getInstance().getDevice().getInfo<CL_DEVICE_VENDOR_ID>();
        const auto encoders = vendor == 0x8086   ? std::vector<std::string>{"h264_qsv -bf 3", "hevc_qsv -bf 3", "hevc_qsv", "av1_qsv"}
                              : vendor == 0x1002 ? std::vector<std::string>{"hevc_amf"}
                                                 : std::vector<std::string>{"hevc_nvenc -bf 3"};
#else
        const std::vector<std::string> encoders{"h264_nvenc -bf 3", "hevc_nvenc -bf 3"};
#endif
        for (const auto& encoder : encoders) {
            SCOPED_TRACE(encoder + " on " + device);
            auto settings = makeVideoSettings(variable.string());
            settings.useHwEncoder = true;
            settings.watermarkInterval = 50;
            settings.encodeOptions = "-c:v " + encoder;
            settings.encodeOutputPath = (tempDir / "variable-out.mkv").string();
            auto video = initVideo(settings);
            ASSERT_EQ(embedVideo(video.get()), 100);
            video.reset();
            EXPECT_EQ(presentationTimes(settings.encodeOutputPath), expected);
        }
    });
}
#endif

TEST_F(WatermarkTest, RefusesToOverwriteTheInputVideo) {
    VideoSettings settings = makeVideoSettings(shortVideoFixture().string());
    settings.encodeOutputPath = shortVideoFixture().string();
    VideoHandle session = initVideo(settings);
    EXPECT_THROW(embedVideo(session.get()), std::runtime_error);
}

TEST_F(WatermarkTest, DecoderPacketFailuresPreserveTheDestination) {
    const fs::path input = tempDir / "rejected-packets.nut";
    const fs::path output = tempDir / "existing.mkv";
    const std::string sentinel = "existing destination must survive";
    for (const bool rejectedTail : {true, false}) {
        SCOPED_TRACE(rejectedTail);
        std::vector<bool> corruptPackets{false, false};
        corruptPackets.insert(corruptPackets.end(), rejectedTail ? 2 : 33, true);
        if (!rejectedTail)
            corruptPackets.push_back(false);
        writeRawPacketFixture(input, corruptPackets);
        {
            std::ofstream file(output, std::ios::binary);
            file << sentinel;
        }
        auto settings = makeVideoSettings(input.string());
        settings.encodeOptions = "-c:v ffv1";
        settings.encodeOutputPath = output.string();
        auto session = initVideo(settings);
        try {
            embedVideo(session.get());
            FAIL() << "Rejected packets must not publish a shortened video";
        } catch (const std::runtime_error& error) { EXPECT_NE(std::string_view(error.what()).find("rejected"), std::string_view::npos) << error.what(); }
        session.reset();
        const auto bytes = readBytes(output);
        EXPECT_EQ(std::string(bytes.begin(), bytes.end()), sentinel);
        EXPECT_EQ(std::distance(fs::directory_iterator(tempDir), fs::directory_iterator{}), 2);
        session = initVideo(settings);
        EXPECT_THROW(detectVideo(session.get()), std::runtime_error);
    }
}

TEST_F(WatermarkTest, DecoderCanRecoverFromRejectedPackets) {
    const fs::path input = tempDir / "recover-packets.nut";
    const fs::path output = tempDir / "recovered.mkv";
    std::vector<bool> corruptPackets(40, true);
    corruptPackets.push_back(false);
    for (int run = 0; run < 2; ++run) {
        corruptPackets.insert(corruptPackets.end(), 32, true);
        corruptPackets.push_back(false);
    }
    writeRawPacketFixture(input, corruptPackets);
    auto settings = makeVideoSettings(input.string());
    settings.encodeOptions = "-c:v ffv1";
    settings.encodeOutputPath = output.string();
    auto session = initVideo(settings);
    EXPECT_EQ(embedVideo(session.get()), 3);
    session.reset();
    EXPECT_EQ(decodeVideoPlanes(output).frames.size(), 3);
    session = initVideo(settings);
    EXPECT_EQ(detectVideo(session.get()), 3);
}

TEST_F(WatermarkTest, ReencodedVideoDropsSourceStatisticsAndKeepsDescriptiveTags) {
    const fs::path input = tempDir / "tagged.nut";
    const fs::path output = tempDir / "retagged.mkv";
    const std::vector<bool> packets(2, false);
    writeRawPacketFixture(input, packets,
        {
            {"BPS",              "99999999"          },
            {"NUMBER_OF_FRAMES", "999"               },
            {"DURATION-eng",     "99:00:00.000000000"},
            {"ENCODER",          "old encoder"       },
            {"title",            "Keep this title"   },
            {"language",         "eng"               }
    });
    auto settings = makeVideoSettings(input.string());
    settings.encodeOptions = "-c:v ffv1";
    settings.encodeOutputPath = output.string();
    auto session = initVideo(settings);
    const AVDictionary* sourceTags = session->videoStream->metadata;
    ASSERT_NE(av_dict_get(sourceTags, "BPS", nullptr, 0), nullptr);
    EXPECT_STREQ(av_dict_get(sourceTags, "BPS", nullptr, 0)->value, "99999999");
    ASSERT_NE(av_dict_get(sourceTags, "DURATION-eng", nullptr, 0), nullptr);
    ASSERT_NE(av_dict_get(sourceTags, "ENCODER", nullptr, 0), nullptr);
    EXPECT_STREQ(av_dict_get(sourceTags, "ENCODER", nullptr, 0)->value, "old encoder");
    EXPECT_EQ(embedVideo(session.get()), 2);
    session.reset();
    video_utils::AVFormatContextPtr result;
    AVFormatContext* rawInput = nullptr;
    ASSERT_EQ(avformat_open_input(&rawInput, output.string().c_str(), nullptr, nullptr), 0);
    result.reset(rawInput);
    ASSERT_GE(avformat_find_stream_info(result.get(), nullptr), 0);
    const int streamIndex = av_find_best_stream(result.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    ASSERT_GE(streamIndex, 0);
    const AVDictionary* tags = result->streams[streamIndex]->metadata;
    EXPECT_EQ(av_dict_get(tags, "BPS", nullptr, 0), nullptr);
    EXPECT_EQ(av_dict_get(tags, "NUMBER_OF_FRAMES", nullptr, 0), nullptr);
    EXPECT_EQ(av_dict_get(tags, "DURATION-eng", nullptr, 0), nullptr);
    const auto* encoder = av_dict_get(tags, "ENCODER", nullptr, 0);
    EXPECT_TRUE(!encoder || std::string_view(encoder->value) != "old encoder");
    ASSERT_NE(av_dict_get(tags, "title", nullptr, 0), nullptr);
    EXPECT_STREQ(av_dict_get(tags, "title", nullptr, 0)->value, "Keep this title");
    ASSERT_NE(av_dict_get(tags, "language", nullptr, 0), nullptr);
    EXPECT_STREQ(av_dict_get(tags, "language", nullptr, 0)->value, "eng");
}

// a muxer header failure must preserve the destination and remove temporary output
TEST_F(WatermarkTest, FailedVideoHeaderPreservesExistingOutput) {
    const fs::path output = tempDir / "existing.mp4";
    const std::string sentinel = "existing destination must survive";
    {
        std::ofstream file(output, std::ios::binary);
        file << sentinel;
    }
    auto settings = makeVideoSettings(shortVideoFixture().string());
    settings.encodeOptions = "-c:v libx264 -preset ultrafast -tag:v BAD!";
    settings.encodeOutputPath = output.string();
    auto video = initVideo(settings);
    EXPECT_THROW(embedVideo(video.get()), std::runtime_error);
    const auto bytes = readBytes(output);
    EXPECT_EQ(std::string(bytes.begin(), bytes.end()), sentinel);
    EXPECT_EQ(std::distance(fs::directory_iterator(tempDir), fs::directory_iterator{}), 1);
}

// a minimal WAV exercises missing-video validation without an external fixture
TEST_F(WatermarkTest, AudioOnlyInputReportsNoVideo) {
    const fs::path input = tempDir / "audio.wav";
    std::array<uint8_t, 844> wave{};
    const auto put16 = [&](size_t offset, uint16_t value) {
        wave[offset] = static_cast<uint8_t>(value);
        wave[offset + 1] = static_cast<uint8_t>(value >> 8);
    };
    const auto put32 = [&](size_t offset, uint32_t value) {
        for (int byte = 0; byte < 4; ++byte)
            wave[offset + byte] = static_cast<uint8_t>(value >> (byte * 8));
    };
    std::memcpy(wave.data(), "RIFF", 4);
    put32(4, static_cast<uint32_t>(wave.size() - 8));
    std::memcpy(wave.data() + 8, "WAVEfmt ", 8);
    put32(16, 16);
    put16(20, 1);
    put16(22, 1);
    put32(24, 8000);
    put32(28, 8000);
    put16(32, 1);
    put16(34, 8);
    std::memcpy(wave.data() + 36, "data", 4);
    put32(40, 800);
    {
        std::ofstream file(input, std::ios::binary);
        file.write(reinterpret_cast<const char*>(wave.data()), wave.size());
    }
    EXPECT_THROW(initVideo(makeVideoSettings(input.string())), std::runtime_error);
}

// an existing directory forces replacement to fail and tests destructor cleanup
TEST_F(WatermarkTest, OutputReplacementFailurePreservesTheDestinationAndCleansTemporaryFiles) {
    const fs::path destination = tempDir / "existing-directory.mp4";
    fs::create_directory(destination);
    {
        std::ofstream file(destination / "sentinel");
        file << "keep";
    }
    {
        OutputFile file;
        file.prepare(destination.string());
        {
            std::ofstream temporary(video_utils::pathFromUtf8(file.path()));
            temporary << "new output";
        }
        EXPECT_THROW(file.commit(), std::system_error);
        EXPECT_TRUE(fs::exists(destination / "sentinel"));
    }
    EXPECT_EQ(std::distance(fs::directory_iterator(tempDir), fs::directory_iterator{}), 1);
}

// MP4 faststart must finish reopening the temporary file before it is published
TEST_F(WatermarkTest, ReplacesExistingMp4OnlyAfterFaststartFinalization) {
    const auto input = tempDir / "input.mkv";
    const auto output = tempDir / "existing.mp4";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true, nullptr, AV_PIX_FMT_NONE, AVCOL_RANGE_MPEG, {}, false, {64, 36});
    {
        std::ofstream sentinel(output);
        sentinel << "old destination";
    }
    auto settings = makeVideoSettings(input.string());
    settings.encodeOptions = "-c:v libx264 -preset ultrafast -movflags +faststart";
    settings.encodeOutputPath = output.string();
    auto video = initVideo(settings);
    ASSERT_EQ(embedVideo(video.get()), 100);
    video.reset();
    EXPECT_EQ(decodeVideoPlanes(output).frames.size(), 100);
    EXPECT_EQ(std::distance(fs::directory_iterator(tempDir), fs::directory_iterator{}), 2);
}

// equivalent HDR samples should produce matching SDR output at both input depths
TEST_F(WatermarkTest, ToneMapsBothEightAndTenBitPqAndHlg) {
    const auto embedFirstLuma = [&](const fs::path& input, const AVColorTransferCharacteristic transfer, const bool deep) {
        const auto output = tempDir / std::format("sdr-{}-{}.mkv", static_cast<int>(transfer), deep);
        writeVideoFixture(input, deep, transfer, true, nullptr, AV_PIX_FMT_NONE, AVCOL_RANGE_MPEG, {}, true, {64, 36});
        auto settings = makeVideoSettings(input.string());
        settings.encodeOptions = "-c:v ffv1";
        settings.encodeOutputPath = output.string();
        auto video = initVideo(settings);
        EXPECT_EQ(embedVideo(video.get()), 100);
        video.reset();
        const auto [sample, tag] = firstVideoLuma(output);
        EXPECT_EQ(tag, AVCOL_TRC_BT709);
        return sample;
    };
    // if HDR conversion is skipped, the result matches this SDR sample
    const int unconverted = embedFirstLuma(tempDir / "sdr-reference.mkv", AVCOL_TRC_BT709, false);
    for (const auto transfer : {AVCOL_TRC_SMPTE2084, AVCOL_TRC_ARIB_STD_B67}) {
        std::array<int, 2> luma{};
        for (const bool deep : {false, true})
            luma[deep ? 1 : 0] = embedFirstLuma(tempDir / std::format("hdr-{}-{}.mkv", static_cast<int>(transfer), deep), transfer, deep);
        EXPECT_NE(luma[0], unconverted) << "HDR samples require an actual conversion before SDR tagging";
        EXPECT_NEAR(luma[0], luma[1], 1) << "transfer " << static_cast<int>(transfer);
    }
}

// synthetic packets test muxer buffering, payloads do not need to be decodable
TEST(VideoMuxTest, EmptyAudioStreamDoesNotRetainTheWholeVideo) {
    using namespace video_utils;
    auto input = std::unique_ptr<AVFormatContext, decltype(&avformat_free_context)>(avformat_alloc_context(), avformat_free_context);
    ASSERT_NE(input, nullptr);
    auto* audio = avformat_new_stream(input.get(), nullptr);
    ASSERT_NE(audio, nullptr);
    audio->codecpar->codec_type = AVMEDIA_TYPE_AUDIO;
    audio->codecpar->codec_id = AV_CODEC_ID_PCM_S16LE;
    audio->codecpar->sample_rate = 8000;
    audio->codecpar->bits_per_coded_sample = 16;
    av_channel_layout_default(&audio->codecpar->ch_layout, 1);
    audio->time_base = {1, 8000};
    AVFormatContext* rawOutput = nullptr;
    ASSERT_EQ(avformat_alloc_output_context2(&rawOutput, nullptr, "matroska", nullptr), 0);
    auto output = std::unique_ptr<AVFormatContext, decltype(&avformat_free_context)>(rawOutput, avformat_free_context);
    auto* video = avformat_new_stream(output.get(), nullptr);
    ASSERT_NE(video, nullptr);
    video->time_base = {1, 1000};
    video->codecpar->codec_type = AVMEDIA_TYPE_VIDEO;
    video->codecpar->codec_id = AV_CODEC_ID_MPEG4;
    video->codecpar->width = video->codecpar->height = 16;
    AuxiliaryMux mux;
    AuxiliaryMuxSetup setup;
    setup.input = input.get();
    setup.output = output.get();
    setup.outputPath = "test.mkv";
    const int64_t defaultInterleaveDelta = output->max_interleave_delta;
    std::string error;
    ASSERT_TRUE(mux.configure(setup, error)) << error;
    EXPECT_EQ(output->max_interleave_delta, defaultInterleaveDelta);
    ASSERT_GT(output->max_interleave_delta, 0);
    ASSERT_EQ(avio_open_dyn_buf(&output->pb), 0);
    ASSERT_GE(avformat_write_header(output.get(), nullptr), 0);
    avio_flush(output->pb);
    const auto headerBytes = avio_tell(output->pb);
    AVPacketPtr packet(av_packet_alloc());
    ASSERT_NE(packet, nullptr);
    for (int i = 0; i < 120; ++i) {
        ASSERT_EQ(av_new_packet(packet.get(), 100000), 0);
        std::memset(packet->data, 0, packet->size);
        packet->stream_index = video->index;
        // the header can change the time base, one packet per second must reach the interleaving limit
        packet->pts = packet->dts = av_rescale_q(i, AVRational{1, 1}, video->time_base);
        packet->duration = av_rescale_q(1, AVRational{1, 1}, video->time_base);
        packet->flags = AV_PKT_FLAG_KEY;
        ASSERT_GE(av_interleaved_write_frame(output.get(), packet.get()), 0);
    }
    avio_flush(output->pb);
    // most packets should be written before the trailer, even with the default limit
    EXPECT_GT(avio_tell(output->pb) - headerBytes, 10000000);
    EXPECT_GE(av_write_trailer(output.get()), 0);
    uint8_t* bytes = nullptr;
    avio_close_dyn_buf(output->pb, &bytes);
    av_free(bytes);
    output->pb = nullptr;
}

TEST_F(WatermarkTest, RejectsAnEncoderThatDisagreesWithTheSelectedBackend) {
    VideoSettings settings = makeVideoSettings(shortVideoFixture().string());
    settings.useHwEncoder = false;
    settings.encodeOptions = "-c:v hevc_nvenc"; // hardware encoder while the pipeline is set to software
    settings.encodeOutputPath = (tempDir / "mismatch.mkv").string();
    VideoHandle session = initVideo(settings);
    EXPECT_THROW(embedVideo(session.get()), std::runtime_error);
}

class RecordingVideoObserver : public VideoObserver {
  public:
    std::vector<VideoProgress> updates;
    std::vector<VideoDetection> detections;
    std::vector<std::string> messages;
    std::stop_source stop;
    fs::path output;
    bool preview = false;
    bool cancelProcessing = false;
    bool publishedAtCompletion = false;
    int previews = 0;
    int previewWidth = 0;
    int previewHeight = 0;
    std::array<int, 3> previewColor{};

    void onProgress(const VideoProgress& progress) override {
        updates.push_back(progress);
        if (cancelProcessing && progress.state == VideoState::Processing && progress.frames > 0)
            stop.request_stop();
        if (progress.state == VideoState::Completed && !output.empty())
            publishedAtCompletion = fs::exists(output) && fs::file_size(output) > 0;
    }
    void onDetection(const VideoDetection& result) override {
        detections.push_back(result);
        if (cancelProcessing && detections.size() == 5)
            stop.request_stop();
    }
    void onLog(const std::string& line) override { messages.push_back(line); }
    bool wantsPreview() const override { return preview; }
    void previewSize(int& width, int& height) const override {
        width = 96;
        height = 54;
    }
    void onPreview(const uint8_t* pixels, const int width, const int height, const int pitch) override {
        EXPECT_LE(width, 96);
        EXPECT_LE(height, 54);
        EXPECT_EQ(pitch, width * 4);
        EXPECT_EQ(pixels[3], 255);
        ++previews;
        previewWidth = width;
        previewHeight = height;
        std::copy_n(pixels, 3, previewColor.begin());
        if (cancelProcessing)
            stop.request_stop();
    }
};

TEST_F(WatermarkTest, FlatVideoFramesWarnAndAllFlatVideosFail) {
    const fs::path input = tempDir / "fade.nut";
    const fs::path output = tempDir / "fade.mkv";
    writeRawPacketFixture(input, std::vector<bool>(5, false), {}, {true, true, false, false, false});
    RecordingVideoObserver observer;
    auto settings = makeVideoSettings(input.string());
    settings.encodeOptions = "-c:v ffv1";
    settings.encodeOutputPath = output.string();
    settings.observer = &observer;
    auto session = initVideo(settings);
    EXPECT_EQ(embedVideo(session.get()), 5);
    session.reset();
    EXPECT_TRUE(std::ranges::any_of(
        observer.messages, [](const std::string& line) { return line.find("Warning: 2 of the 5 frames selected for watermarking had too little variation in brightness") != std::string::npos; }));

    const std::string sentinel = "old destination";
    {
        std::ofstream file(output, std::ios::binary);
        file << sentinel;
    }
    writeRawPacketFixture(input, std::vector<bool>(3, false), {}, std::vector<bool>(3, true));
    session = initVideo(settings);
    try {
        embedVideo(session.get());
        FAIL() << "A video without any watermarked frame must fail";
    } catch (const std::runtime_error& error) { EXPECT_NE(std::string_view(error.what()).find("variation in brightness"), std::string_view::npos) << error.what(); }
    session.reset();
    const auto bytes = readBytes(output);
    EXPECT_EQ(std::string(bytes.begin(), bytes.end()), sentinel);
    EXPECT_EQ(std::distance(fs::directory_iterator(tempDir), fs::directory_iterator{}), 2);
}

TEST(VideoObserverTest, ValidatesSoftwareAndHardwareChoicesWithoutOpeningFiles) {
    EXPECT_NO_THROW(validateVideoEncoderOptions("-c:v libx265 -crf 20", false));
    EXPECT_THROW(validateVideoEncoderOptions("-c:v hevc_nvenc", false), std::invalid_argument);
    EXPECT_THROW(validateVideoEncoderOptions("-c:v hevc_qsv", false), std::invalid_argument);
    EXPECT_THROW(validateVideoEncoderOptions("-c:v libx265", true), std::invalid_argument);
    EXPECT_THROW(validateVideoEncoderOptions("-crf 20", false), std::invalid_argument);
    EXPECT_THROW(validateVideoEncoderOptions("-c:v unknown_encoder", false), std::invalid_argument);
}

TEST(VideoObserverTest, CancelsBeforeOpeningInput) {
    auto settings = makeVideoSettings("does-not-exist.mkv");
    std::stop_source stop;
    stop.request_stop();
    settings.stopToken = stop.get_token();
    EXPECT_THROW(initVideo(settings), VideoCancelled);
}

TEST(VideoObserverTest, HandlesUnknownDurationVariableTimingAndDisplayTransforms) {
    VideoSession session;
    RecordingVideoObserver observer;
    session.settings.observer = &observer;
    session.inputFormatCtx.reset(avformat_alloc_context());
    ASSERT_TRUE(session.inputFormatCtx);
    session.inputFormatCtx->duration = AV_NOPTS_VALUE;
    AVStream* stream = avformat_new_stream(session.inputFormatCtx.get(), nullptr);
    ASSERT_NE(stream, nullptr);
    stream->codecpar->width = 720;
    stream->codecpar->height = 576;
    stream->codecpar->format = AV_PIX_FMT_YUV420P;
    stream->codecpar->codec_id = AV_CODEC_ID_H264;
    stream->time_base = {1, 1000};
    stream->start_time = 10000;
    stream->duration = AV_NOPTS_VALUE;
    session.videoStream = stream;
    session.inputDecoderCtx.reset(avcodec_alloc_context3(nullptr));
    ASSERT_TRUE(session.inputDecoderCtx);
    video_utils::AVFramePtr frame(av_frame_alloc());
    ASSERT_TRUE(frame);
    frame->pts = frame->best_effort_timestamp = 12000;
    frame->duration = 500;
    session.progress.frames = 10;
    video_utils::reportProgress(&session, VideoState::Processing, true, frame.get());
    EXPECT_LT(observer.updates.back().fraction, 0.0);
    EXPECT_LT(observer.updates.back().remainingSeconds, 0.0);
    stream->duration = 10000;
    video_utils::reportProgress(&session, VideoState::Processing, true, frame.get());
    EXPECT_DOUBLE_EQ(observer.updates.back().fraction, .25);
    frame->pts = frame->best_effort_timestamp = 12750;
    frame->duration = 250;
    video_utils::reportProgress(&session, VideoState::Processing, true, frame.get());
    EXPECT_DOUBLE_EQ(observer.updates.back().fraction, .3);
    stream->nb_frames = 40;
    video_utils::reportProgress(&session, VideoState::Processing, true, frame.get());
    EXPECT_DOUBLE_EQ(observer.updates.back().fraction, .25);
    AVPacketSideData* display = av_packet_side_data_new(&stream->codecpar->coded_side_data, &stream->codecpar->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX, 9 * sizeof(int32_t), 0);
    ASSERT_NE(display, nullptr);
    const std::array<int32_t, 9> rotated{0, 65536, 0, -65536, 0, 0, 0, 0, 1 << 30};
    std::memcpy(display->data, rotated.data(), sizeof(rotated));
    video_utils::reportProgress(&session, VideoState::Processing);
    EXPECT_EQ(observer.updates.back().displayTransform, (std::array<double, 4>{0, 1, -1, 0}));
    const std::array<int32_t, 9> mirrored{-65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30};
    std::memcpy(display->data, mirrored.data(), sizeof(mirrored));
    video_utils::reportProgress(&session, VideoState::Processing);
    EXPECT_EQ(observer.updates.back().displayTransform, (std::array<double, 4>{-1, 0, 0, 1}));
    video_utils::reportProgress(&session, VideoState::Completed);
    EXPECT_DOUBLE_EQ(observer.updates.back().fraction, 1.0);
    EXPECT_DOUBLE_EQ(observer.updates.back().remainingSeconds, 0.0);
}

TEST_F(WatermarkTest, VideoPreviewRespectsNonSquarePixels) {
    const fs::path input = tempDir / "preview-aspect.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true);
    for (const bool wide : {false, true}) {
        RecordingVideoObserver observer;
        observer.preview = true;
        auto settings = makeVideoSettings(input.string());
        settings.observer = &observer;
        auto video = initVideo(settings);
        video->inputFormatCtx->streams[video->videoStreamIndex]->sample_aspect_ratio = wide ? AVRational{2, 1} : AVRational{1, 2};
        detectVideo(video.get());
        EXPECT_GT(observer.previews, 0);
        EXPECT_EQ(observer.previewWidth, wide ? 96 : 48);
        EXPECT_EQ(observer.previewHeight, wide ? 27 : 54);
    }
}

TEST(VideoObserverTest, PreviewUsesTheColorMatrixOfTheStream) {
    for (const auto& [matrix, red, green, blue] : {
             std::tuple{AVCOL_SPC_BT709,     188, 113, 130},
             std::tuple{AVCOL_SPC_SMPTE170M, 181, 104, 130}
    }) {
        VideoSession session;
        RecordingVideoObserver observer;
        observer.preview = true;
        session.settings.observer = &observer;
        session.inputFormatCtx.reset(avformat_alloc_context());
        ASSERT_TRUE(session.inputFormatCtx);
        AVStream* stream = avformat_new_stream(session.inputFormatCtx.get(), nullptr);
        ASSERT_NE(stream, nullptr);
        stream->codecpar->color_space = matrix;
        session.videoStream = stream;
        session.inputDecoderCtx.reset(avcodec_alloc_context3(nullptr));
        ASSERT_TRUE(session.inputDecoderCtx);
        session.inputDecoderCtx->colorspace = AVCOL_SPC_BT470BG;
        video_utils::AVFramePtr frame(av_frame_alloc());
        ASSERT_TRUE(frame);
        frame->format = AV_PIX_FMT_YUV420P;
        frame->width = 64;
        frame->height = 36;
        ASSERT_EQ(av_frame_get_buffer(frame.get(), 0), 0);
        for (const auto& [plane, value] : {
                 std::pair{0, 128},
                 std::pair{1, 128},
                 std::pair{2, 160}
        })
            std::memset(frame->data[plane], value, static_cast<size_t>(frame->linesize[plane]) * (plane == 0 ? 36 : 18));
        video_utils::previewVideoFrame(&session, frame.get(), false);
        ASSERT_EQ(observer.previews, 1);
        EXPECT_NEAR(observer.previewColor[0], red, 2);
        EXPECT_NEAR(observer.previewColor[1], green, 2);
        EXPECT_NEAR(observer.previewColor[2], blue, 2);
    }
}

TEST(VideoMediaTest, AcceptsOnlyMkvAndMp4OutputPaths) {
    for (const char* path : {"output.mkv", "output.mp4", "output.MKV", "output.Mp4"})
        EXPECT_NO_THROW(validateVideoOutputPath(path));
    for (const char* path : {"", "output", "output.avi", "output.ts", "output.mts", "output.mov", "output.webm", "output.wmv", "output.mkv.ts"})
        EXPECT_THROW(validateVideoOutputPath(path), std::invalid_argument) << path;
}

TEST_F(WatermarkTest, VideoBatchReservesDistinctNamesAndKeepsExistingFiles) {
    const fs::path first = tempDir / "first" / "clip.mkv";
    const fs::path second = tempDir / "second" / "clip.mp4";
    fs::create_directories(first.parent_path());
    fs::create_directories(second.parent_path());
    const fs::path output = tempDir / "output";
    fs::create_directories(output);
    std::ofstream(output / "clip_watermarked.mkv") << "keep this file";
    const auto jobs = prepareVideoBatch({first.string(), second.string(), first.string()}, output.string(), false);
    ASSERT_EQ(jobs.size(), 2);
    EXPECT_EQ(fs::path(jobs[0].outputPath).filename(), "clip_watermarked_2.mkv");
    EXPECT_EQ(fs::path(jobs[1].outputPath).filename(), "clip_watermarked_3.mkv");
    EXPECT_NE(jobs[0].id, jobs[1].id);
    const auto report = prepareVideoBatch({first.string()}, output.string(), true);
    ASSERT_EQ(report.size(), 1);
    EXPECT_EQ(fs::path(report[0].outputPath).extension(), ".csv");
    EXPECT_THROW(prepareVideoBatch({first.string()}, output.string(), false, "ts"), std::invalid_argument);
}

TEST(VideoBatchTest, CancellationDoesNotInitializeAnUnavailableDevice) {
    VideoBatchSettings settings;
    settings.detect = true;
    settings.video = makeVideoSettings("missing-input.mkv");
    settings.deviceIndex = std::numeric_limits<int>::max();
    VideoBatchControl control;
    control.cancel();
    const auto result = runVideoBatch(settings,
        {
            {1, "missing-input.mkv", "missing-output.csv"}
    },
        control);
    EXPECT_EQ(result.cancelled, 1);
    EXPECT_EQ(result.succeeded, 0);
    EXPECT_EQ(result.failed, 0);
}

TEST_F(WatermarkTest, VideoBatchDiscoveryIsFlatAndIgnoresItsOutputSubfolder) {
    const fs::path directory = tempDir / "videos";
    fs::create_directories(directory / "watermark_output");
    std::ofstream(directory / "source.MKV") << "test";
    std::ofstream(directory / "notes.txt") << "test";
    std::ofstream(directory / ".watermark-test.tmp") << "test";
    std::ofstream(directory / "watermark_output" / "source_watermarked.mkv") << "test";
    const auto files = getValidVideoFiles(directory);
    ASSERT_EQ(files.size(), 1);
    EXPECT_EQ(files.front().filename(), "source.MKV");
}

class RecordingBatchObserver : public VideoBatchObserver {
  public:
    VideoBatchControl* control = nullptr;
    bool skipFirst = false;
    bool cancelFirst = false;
    fs::path createDuringProcessing;
    bool created = false;
    std::vector<VideoBatchUpdate> updates;
    void onUpdate(const VideoBatchUpdate& update) override {
        updates.push_back(update);
        if (update.id == 1 && update.state == VideoBatchState::Probing) {
            if (skipFirst) {
                EXPECT_FALSE(control->skipCurrent(2));
                EXPECT_TRUE(control->skipCurrent(1));
            }
            if (cancelFirst)
                control->cancel();
        }
        if (skipFirst && update.id == 2 && update.state == VideoBatchState::Probing)
            EXPECT_FALSE(control->skipCurrent(1));
        if (!createDuringProcessing.empty() && !created && update.state == VideoBatchState::Processing) {
            std::ofstream(createDuringProcessing, std::ios::binary) << "created after planning";
            created = true;
        }
    }
};

TEST_F(WatermarkTest, VideoBatchContinuesAfterBadInputAndWritesRawDetectionReports) {
    const fs::path input = tempDir / "valid.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true);
    const auto jobs = prepareVideoBatch({(tempDir / "missing.mkv").string(), input.string()}, (tempDir / "reports").string(), true);
    VideoBatchSettings settings;
    settings.detect = true;
    settings.video = makeVideoSettings(input.string());
    settings.video.watermarkInterval = 2;
    VideoBatchControl control;
    RecordingBatchObserver observer;
    const auto result = runVideoBatch(settings, jobs, control, &observer);
    EXPECT_EQ(result.failed, 1);
    EXPECT_EQ(result.succeeded, 1);
    EXPECT_FALSE(fs::exists(jobs[0].outputPath));
    std::ifstream report(jobs[1].outputPath);
    std::string line;
    ASSERT_TRUE(std::getline(report, line));
    EXPECT_EQ(line, "frame,time_seconds,correlation");
    ASSERT_TRUE(std::getline(report, line));
    EXPECT_EQ(line.find('%'), std::string::npos);
    EXPECT_GT(result.results[1].detections, 0);
    EXPECT_EQ(result.results[1].progress.fraction, 1.0);
}

TEST_F(WatermarkTest, VideoBatchRejectsOverlappingOutputsBeforeStartingWorkers) {
    const auto input = tempDir / "source.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true);
    const auto original = readBytes(input);
    VideoBatchSettings settings;
    settings.video = makeVideoSettings(input.string());
    settings.video.encodeOptions = "-c:v ffv1";
    const auto output = (tempDir / "output.mkv").string();
    for (const bool detect : {false, true}) {
        settings.detect = detect;
        VideoBatchControl control;
        EXPECT_THROW(runVideoBatch(settings,
                         {
                             {1, input.string(), output},
                             {2, input.string(), output}
        },
                         control),
            std::invalid_argument);
        EXPECT_THROW(runVideoBatch(settings,
                         {
                             {1, input.string(), input.string()}
        },
                         control),
            std::invalid_argument);
        EXPECT_THROW(runVideoBatch(settings,
                         {
                             {1, input.string(), output                          },
                             {2, output,         (tempDir / "other.mkv").string()}
        },
                         control),
            std::invalid_argument);
        EXPECT_FALSE(fs::exists(output));
    }
    VideoBatchControl control;
    settings.detect = false;
    EXPECT_THROW(runVideoBatch(settings,
                     {
                         {1, input.string(), (tempDir / "output.ts").string()}
    },
                     control),
        std::invalid_argument);
    EXPECT_EQ(readBytes(input), original);
}

TEST_F(WatermarkTest, VideoBatchObserverFailuresCancelAndJoinEveryWorker) {
    const auto input = tempDir / "source.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true);
    VideoBatchSettings settings;
    settings.video = makeVideoSettings(input.string());
    settings.video.encodeOptions = "-c:v ffv1";
    for (int device = 0; device < static_cast<int>(getAvailableDevices().size()); ++device)
        settings.deviceIndices.push_back(device);
    for (const int stage : {0, 1, 2}) {
        struct Throw : VideoBatchObserver {
            int stage;
            explicit Throw(const int stage) : stage(stage) {}
            void onUpdate(const VideoBatchUpdate& update) override {
                if (stage == 0 || (stage == 1 && update.state == VideoBatchState::Processing))
                    throw std::runtime_error("progress observer stopped");
            }
            void onLog(std::uint64_t, const std::string&) override {
                if (stage == 2)
                    throw std::runtime_error("log observer stopped");
            }
        } observer(stage);
        const auto output = tempDir / ("observer-" + std::to_string(stage));
        const auto jobs = prepareVideoBatch({input.string()}, output.string(), false);
        VideoBatchControl control;
        try {
            runVideoBatch(settings, jobs, control, &observer);
            FAIL() << "The observer exception was not returned";
        } catch (const std::runtime_error& error) { EXPECT_EQ(std::string(error.what()), stage == 2 ? "log observer stopped" : "progress observer stopped"); }
        EXPECT_TRUE(control.cancelled());
        EXPECT_TRUE(fs::is_empty(output));
        EXPECT_FALSE(control.skipCurrent());
    }
}

TEST_F(WatermarkTest, VideoBatchCanSkipTheCurrentFileAndCancelPendingFiles) {
    const fs::path input = tempDir / "valid.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true);
    const fs::path second = tempDir / "second.mkv";
    fs::copy_file(input, second);
    const auto jobs = prepareVideoBatch({input.string(), second.string()}, (tempDir / "reports").string(), true);
    VideoBatchSettings settings;
    settings.detect = true;
    settings.video = makeVideoSettings(input.string());
    {
        VideoBatchControl control;
        RecordingBatchObserver observer;
        observer.control = &control;
        observer.skipFirst = true;
        const auto result = runVideoBatch(settings, jobs, control, &observer);
        EXPECT_EQ(result.skipped, 1);
        EXPECT_EQ(result.succeeded, 1);
        EXPECT_FALSE(fs::exists(jobs[0].outputPath));
    }
    {
        VideoBatchControl control;
        RecordingBatchObserver observer;
        observer.control = &control;
        observer.cancelFirst = true;
        const auto result = runVideoBatch(settings, jobs, control, &observer);
        EXPECT_EQ(result.cancelled, 2);
        EXPECT_EQ(result.succeeded, 0);
    }
}

TEST_F(WatermarkTest, VideoBatchPublicationCannotReplaceAFileCreatedAfterPlanning) {
    const fs::path input = tempDir / "valid.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true);
    for (const bool detect : {false, true}) {
        const auto jobs = prepareVideoBatch({input.string()}, (tempDir / (detect ? "reports" : "encoded")).string(), detect);
        VideoBatchSettings settings;
        settings.detect = detect;
        settings.video = makeVideoSettings(input.string());
        settings.video.encodeOptions = "-c:v ffv1";
        VideoBatchControl control;
        RecordingBatchObserver observer;
        observer.createDuringProcessing = fs::path(jobs[0].outputPath);
        const auto result = runVideoBatch(settings, jobs, control, &observer);
        EXPECT_TRUE(observer.created);
        EXPECT_EQ(result.failed, 1);
        EXPECT_EQ(result.succeeded, 0);
        const auto data = readBytes(jobs[0].outputPath);
        EXPECT_EQ(std::string(data.begin(), data.end()), "created after planning");
        EXPECT_EQ(std::distance(fs::directory_iterator(fs::path(jobs[0].outputPath).parent_path()), fs::directory_iterator{}), 1);
    }
}

TEST_F(WatermarkTest, VideoBatchEmbeddingMatchesSingleVideoAndNeverRequestsPreview) {
    const fs::path input = tempDir / "valid.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true);
    auto videoSettings = makeVideoSettings(input.string());
    videoSettings.encodeOptions = "-c:v ffv1";
    videoSettings.encodeOutputPath = (tempDir / "single.mkv").string();
    {
        auto video = initVideo(videoSettings);
        embedVideo(video.get());
    }
    const auto jobs = prepareVideoBatch({input.string()}, (tempDir / "batch").string(), false);
    RecordingVideoObserver preview;
    preview.preview = true;
    VideoBatchSettings settings;
    settings.video = videoSettings;
    settings.video.observer = &preview;
    VideoBatchControl control;
    const auto result = runVideoBatch(settings, jobs, control);
    ASSERT_EQ(result.succeeded, 1);
    EXPECT_EQ(decodeVideoPlanes(jobs[0].outputPath).frames, decodeVideoPlanes(videoSettings.encodeOutputPath).frames);
    EXPECT_EQ(preview.previews, 0);
}

#if defined(_USE_OPENCL_)
TEST(OpenCLCacheTest, DeviceOwnersKeepBuffersAndProgramsAcrossThreadsAndSelections) {
    if (getAvailableDevices().size() < 2)
        GTEST_SKIP() << "Two OpenCL GPUs are required";
    OclQueueManager::initialize(0);
    const auto first = OclQueueManager::current();
    const auto program = cl_utils::OpenCLKernelCache<3>::getProgram();
    OclArray<uint8_t> buffer = OclArray<uint8_t>::zeros(256, first->getQueueRaw());
    OclQueueManager::initialize(1);
    const auto second = OclQueueManager::current();
    const auto otherProgram = cl_utils::OpenCLKernelCache<3>::getProgram();
    EXPECT_NE(first->getContextRaw(), second->getContextRaw());
    EXPECT_NE(program(), otherProgram());
    auto clone = buffer.clone();
    EXPECT_EQ(clone.getOwner(), first);
    auto release = std::async(std::launch::async, [owned = std::move(buffer)]() mutable {
        std::array<uint8_t, 256> values;
        owned.toHost(values.data());
        EXPECT_TRUE(std::ranges::all_of(values, [](const auto value) { return value == 0; }));
        owned = {};
    });
    release.get();
    OclQueueManager::initialize(0);
    EXPECT_EQ(OclQueueManager::current(), first);
    EXPECT_EQ(cl_utils::OpenCLKernelCache<3>::getProgram()(), program());
}
#endif

#if defined(_USE_GPU_)
TEST_F(WatermarkTest, MultiDeviceVideoBatchMatchesIsolatedFilesAndPublishesOneReportPerInput) {
    if (getAvailableDevices().size() < 2)
        GTEST_SKIP() << "Two GPUs are required";
    const fs::path input = tempDir / "reference.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true);
    auto singleSettings = makeVideoSettings(input.string());
    singleSettings.encodeOptions = "-c:v ffv1";
    singleSettings.encodeOutputPath = (tempDir / "single.mkv").string();
    {
        auto session = initVideo(singleSettings);
        embedVideo(session.get());
    }
    std::vector<std::string> inputs;
    for (int index = 0; index < 6; ++index) {
        const auto path = tempDir / ("source" + std::to_string(index) + ".mkv");
        fs::copy_file(input, path);
        inputs.push_back(path.string());
    }
    const auto expected = decodeVideoPlanes(singleSettings.encodeOutputPath).frames;
    VideoBatchSettings settings;
    settings.video = singleSettings;
    using Frames = decltype(decodeVideoPlanes(input.string()).frames);
    std::map<int, Frames> isolated;
    isolated.emplace(0, expected);
    for (int device = 0; device < static_cast<int>(getAvailableDevices().size()); ++device) {
        settings.deviceIndices.push_back(device);
        if (device == 0)
            continue;
        initializeEnvironment(device);
        singleSettings.encodeOutputPath = (tempDir / ("single-device-" + std::to_string(device) + ".mkv")).string();
        {
            auto session = initVideo(singleSettings);
            embedVideo(session.get());
        }
        isolated.emplace(device, decodeVideoPlanes(singleSettings.encodeOutputPath).frames);
    }
    for (const bool race : {false, true}) {
        settings.accelerateFinal = race;
        const auto folder = tempDir / (race ? "race" : "parallel");
        const auto jobs = prepareVideoBatch(inputs, folder.string(), false);
        VideoBatchControl control;
        const auto result = runVideoBatch(settings, jobs, control);
        ASSERT_EQ(result.succeeded, inputs.size());
        EXPECT_EQ(result.failed, 0);
        for (std::size_t index = 0; index < jobs.size(); ++index)
            EXPECT_TRUE(decodeVideoPlanes(jobs[index].outputPath).frames == isolated.at(result.results[index].deviceIndex))
                << "file " << index << " on device " << result.results[index].deviceIndex << (race ? " with final acceleration" : "");
        EXPECT_EQ(std::distance(fs::directory_iterator(folder), fs::directory_iterator{}), inputs.size());
        settings.detect = true;
        std::vector<std::string> encoded;
        for (const auto& job : jobs)
            encoded.push_back(job.outputPath);
        const auto reports = prepareVideoBatch(encoded, (folder / "reports").string(), true);
        VideoBatchControl detectControl;
        const auto detected = runVideoBatch(settings, reports, detectControl);
        ASSERT_EQ(detected.succeeded, inputs.size());
        for (const auto& view : detected.results)
            EXPECT_GT(view.detections, 0);
        for (const auto& report : reports) {
            const auto data = readBytes(report.outputPath);
            EXPECT_EQ(std::count(data.begin(), data.end(), '\n'), expected.size() + 1);
        }
        EXPECT_EQ(std::distance(fs::directory_iterator(folder / "reports"), fs::directory_iterator{}), inputs.size());
        settings.detect = false;
    }
    initializeEnvironment(0);
}
#endif

TEST(VideoMediaTest, CancelsSourceProbeBeforeOpeningInput) {
    std::stop_source stop;
    stop.request_stop();
    EXPECT_THROW(probeVideoSource("missing-video.mkv", stop.get_token()), VideoCancelled);
    EXPECT_THROW(probeVideoSource("missing-video.mkv"), std::runtime_error);
}

TEST_F(WatermarkTest, SourceProbeReportsDepthChromaAndHdrWithoutChangingDevice) {
    const int device = getCurrentDeviceIndex();
    for (const bool hdr : {false, true}) {
        const fs::path path = tempDir / (hdr ? "probe-hdr.mkv" : "probe-sdr.mkv");
        writeVideoFixture(path, hdr, hdr ? AVCOL_TRC_SMPTE2084 : AVCOL_TRC_BT709, false, nullptr, hdr ? AV_PIX_FMT_YUV444P10LE : AV_PIX_FMT_YUV422P);
        const VideoSourceInfo source = probeVideoSource(path.string());
        EXPECT_EQ(source.width, 16);
        EXPECT_EQ(source.height, 16);
        EXPECT_EQ(source.bitDepth, hdr ? 10 : 8);
        EXPECT_EQ(source.pixelFormat, hdr ? "yuv444p10le" : "yuv422p");
        EXPECT_EQ(source.dynamicRange, hdr ? "PQ HDR" : "SDR");
        EXPECT_EQ(source.codec, "ffv1");
        EXPECT_GT(source.durationSeconds, 0.0);
        EXPECT_GT(source.bytes, 0);
        EXPECT_EQ(source.audioTracks, 0u);
        EXPECT_EQ(source.subtitleTracks, 0u);
        EXPECT_EQ(getCurrentDeviceIndex(), device);
    }
}

TEST_F(WatermarkTest, RejectedVideoContainerPreservesExistingDestination) {
    const fs::path output = tempDir / "existing.ts";
    const std::string sentinel = "keep the existing file";
    {
        std::ofstream file(output, std::ios::binary);
        file << sentinel;
    }
    auto settings = makeVideoSettings(shortVideoFixture().string());
    settings.encodeOutputPath = output.string();
    auto video = initVideo(settings);
    EXPECT_THROW(embedVideo(video.get()), std::invalid_argument);
    const auto bytes = readBytes(output);
    EXPECT_EQ(std::string(bytes.begin(), bytes.end()), sentinel);
    EXPECT_EQ(std::distance(fs::directory_iterator(tempDir), fs::directory_iterator{}), 1);
}

TEST_F(WatermarkTest, VideoObserverReportsFinalizedOutputAndPreviewDoesNotChangePixels) {
    const fs::path input = tempDir / "observer-input.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true, nullptr, AV_PIX_FMT_YUV444P, AVCOL_RANGE_MPEG, {}, true);
    RecordingVideoObserver observer;
    observer.preview = true;
    observer.output = tempDir / "observer-output.mkv";
    auto settings = makeVideoSettings(input.string());
    settings.encodeOptions = "-c:v ffv1";
    settings.encodeOutputPath = observer.output.string();
    settings.observer = &observer;
    settings.watermarkInterval = 3;
    {
        auto video = initVideo(settings);
        EXPECT_EQ(embedVideo(video.get()), 100);
    }
    ASSERT_FALSE(observer.updates.empty());
    EXPECT_EQ(observer.updates.back().state, VideoState::Completed);
    EXPECT_EQ(observer.updates.back().frames, 100U);
    EXPECT_EQ(observer.updates.back().selectedFrames, 34U);
    EXPECT_DOUBLE_EQ(observer.updates.back().fraction, 1.0);
    EXPECT_TRUE(observer.publishedAtCompletion);
    EXPECT_GT(observer.previews, 0);
    EXPECT_TRUE(std::ranges::any_of(observer.updates, [](const auto& update) { return update.state == VideoState::Finalizing; }));
    settings.observer = nullptr;
    settings.encodeOutputPath = (tempDir / "observer-disabled.mkv").string();
    {
        auto video = initVideo(settings);
        EXPECT_EQ(embedVideo(video.get()), 100);
    }
    EXPECT_EQ(decodeVideoPlanes(observer.output).frames, decodeVideoPlanes(settings.encodeOutputPath).frames);
}

TEST_F(WatermarkTest, VideoDetectionObserverReportsSelectedFramesAndCancels) {
    const auto input = tempDir / "observer-detect.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true);
    RecordingVideoObserver observer;
    observer.cancelProcessing = true;
    auto settings = makeVideoSettings(input.string());
    settings.watermarkInterval = 3;
    settings.observer = &observer;
    settings.stopToken = observer.stop.get_token();
    auto video = initVideo(settings);
    EXPECT_THROW(detectVideo(video.get()), VideoCancelled);
    ASSERT_EQ(observer.detections.size(), 5U);
    for (size_t index = 0; index < observer.detections.size(); ++index) {
        EXPECT_EQ(observer.detections[index].frame, 1U + index * 3);
        EXPECT_TRUE(std::isfinite(observer.detections[index].correlation));
    }
    ASSERT_FALSE(observer.updates.empty());
    EXPECT_EQ(observer.updates.back().state, VideoState::Cancelled);
}

TEST_F(WatermarkTest, CancelledVideoEmbeddingKeepsTheDestinationAndRemovesTemporaryOutput) {
    RecordingVideoObserver observer;
    observer.cancelProcessing = true;
    observer.preview = true;
    const auto output = tempDir / "observer-preserved.mkv";
    {
        std::ofstream existing(output);
        existing << "keep me";
    }
    auto settings = makeVideoSettings(shortVideoFixture().string());
    settings.encodeOutputPath = output.string();
    settings.observer = &observer;
    settings.stopToken = observer.stop.get_token();
    {
        auto video = initVideo(settings);
        EXPECT_THROW(embedVideo(video.get()), VideoCancelled);
    }
    std::ifstream existing(output);
    const std::string content((std::istreambuf_iterator<char>(existing)), std::istreambuf_iterator<char>());
    EXPECT_EQ(content, "keep me");
    for (const auto& file : fs::directory_iterator(tempDir))
        EXPECT_FALSE(file.path().filename().string().starts_with(".watermark-"));
}

#if defined(_USE_GPU_)
// cancelled videos may leave GPU work that still uses its frames
TEST_F(WatermarkTest, GpuVideosStayTheSameAfterCancellationAndWithPreview) {
    // progress updates are too rare to stop such a short video, the preview is asked for at every frame
    struct StoppingObserver : RecordingVideoObserver {
        mutable int calls = 0;
        bool wantsPreview() const override {
            if (cancelProcessing && ++calls == 20)
                std::stop_source(stop).request_stop();
            return preview;
        }
    };
    session.reset();
    const auto input = tempDir / "cancel-gpu.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true, "libx265", AV_PIX_FMT_YUV420P, AVCOL_RANGE_MPEG,
        {
            {"preset",      "ultrafast"         },
            {"x265-params", "lossless=1:pools=2"}
    },
        false, {640, 360});
    const auto devices = getAvailableDevices();
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex)));
        for (const bool hardware : {false, true}) {
            SCOPED_TRACE(devices[deviceIndex] + (hardware ? " GPU decode" : " CPU decode"));
            const auto output = tempDir / std::format("cancel-gpu-{}-{}.mkv", deviceIndex, hardware);
            const auto run = [&](const bool embed, const bool cancel, const bool preview = false) {
                StoppingObserver observer;
                observer.cancelProcessing = cancel;
                observer.preview = preview;
                auto settings = makeVideoSettings(input.string());
                settings.useHwDecoder = hardware;
                settings.encodeOptions = "-c:v ffv1";
                settings.observer = &observer;
                settings.stopToken = observer.stop.get_token();
                if (embed)
                    settings.encodeOutputPath = output.string();
                auto video = initVideo(settings);
                const auto process = [&] { return embed ? embedVideo(video.get()) : detectVideo(video.get()); };
                if (cancel)
                    EXPECT_THROW(process(), VideoCancelled);
                else
                    EXPECT_EQ(process(), 100);
                EXPECT_EQ(observer.previews > 0, preview);
                return observer.detections;
            };
            const auto detections = run(false, false);
            ASSERT_EQ(detections.size(), 100U);
            run(true, false);
            const auto embedded = decodeVideoPlanes(output);
            for (int repeat = 0; repeat < 3; ++repeat) {
                EXPECT_EQ(run(false, true).size(), 5U);
                run(true, true);
            }
            const auto repeated = run(false, false);
            ASSERT_EQ(repeated.size(), detections.size());
            for (size_t index = 0; index < detections.size(); ++index) {
                EXPECT_EQ(repeated[index].frame, index + 1);
                EXPECT_EQ(repeated[index].correlation, detections[index].correlation) << "frame " << index;
            }
            for (const bool preview : {false, true}) {
                run(true, false, preview);
                EXPECT_EQ(decodeVideoPlanes(output).frames, embedded.frames);
            }
        }
    }
}
#endif

TEST_F(WatermarkTest, RejectsAnEncodeOptionsStringWithoutAnEncoder) {
    VideoSettings settings = makeVideoSettings(shortVideoFixture().string());
    settings.encodeOptions = "-preset ultrafast -crf 20";
    settings.encodeOutputPath = (tempDir / "nocodec.mkv").string();
    VideoHandle session = initVideo(settings);
    EXPECT_THROW(embedVideo(session.get()), std::runtime_error);
}

TEST_F(WatermarkTest, RejectsHybridHardwareEncodersWhenCpuEncodingIsSelected) {
    for (const char* codec : {"h264_qsv", "h264_mf"}) {
        auto settings = makeVideoSettings(shortVideoFixture().string());
        settings.encodeOptions = std::string("-c:v ") + codec;
        settings.encodeOutputPath = (tempDir / "hybrid-mismatch.mkv").string();
        auto video = initVideo(settings);
        EXPECT_THROW(embedVideo(video.get()), std::runtime_error);
    }
}

#if defined(_USE_EIGEN_)
TEST_F(WatermarkTest, EigenRejectsHardwareVideoEncodingBeforeOpeningInput) {
    auto settings = makeVideoSettings("missing-input.mkv");
    settings.useHwEncoder = true;
    EXPECT_THROW(initVideo(settings), std::invalid_argument);
}
#endif

// repair invalid DTS values without changing timestamps that are already valid
TEST(VideoTimestampTest, RepairsOnlyInvalidDecodeTimestamps) {
    int64_t lastDts = AV_NOPTS_VALUE;
    AVPacket packet{};
    packet.pts = 100;
    packet.dts = 90;
    EXPECT_FALSE(video_utils::enforceMonotonicDts(&packet, lastDts));
    EXPECT_EQ(lastDts, 90);
    packet.pts = 101;
    packet.dts = 90;
    EXPECT_TRUE(video_utils::enforceMonotonicDts(&packet, lastDts));
    EXPECT_EQ(packet.dts, 91);
    EXPECT_EQ(packet.pts, 101);
    packet.pts = 91;
    packet.dts = 105;
    EXPECT_TRUE(video_utils::enforceMonotonicDts(&packet, lastDts));
    EXPECT_EQ(packet.dts, 92);
    EXPECT_EQ(packet.pts, 92);
}

TEST(VideoTimestampTest, RebuildsDecodeTimestampsOfVariableFrameRates) {
    // coded order of a B-pyramid, presentation times of a variable rate
    const std::array<int64_t, 9> times{1000, 1010, 1045, 1050, 1120, 1130, 1210, 1215, 1300};
    constexpr std::array<int, 9> codedOrder{0, 4, 2, 1, 3, 8, 6, 5, 7};
    constexpr int64_t frameTicks = 33;
    video_utils::PresentationOrderDts timestamps;
    int64_t last = std::numeric_limits<int64_t>::min();
    for (size_t packet = 0; packet < codedOrder.size(); ++packet) {
        const int64_t pts = times[codedOrder[packet]];
        const int64_t nominalDts = times[0] + ((static_cast<int64_t>(packet) - 2) * frameTicks);
        const int64_t dts = timestamps.next(pts, nominalDts, frameTicks);
        EXPECT_GT(dts, last) << packet;
        EXPECT_LE(dts, pts) << packet;
        last = dts;
    }
    // without reordering the dts is the pts
    video_utils::PresentationOrderDts intraOnly;
    for (const int64_t pts : times)
        EXPECT_EQ(intraOnly.next(pts, pts, frameTicks), pts);
    EXPECT_EQ(video_utils::PresentationOrderDts().next(AV_NOPTS_VALUE, 5, frameTicks), 5);
}

TEST(VideoTimestampTest, MatchesHiddenFramesByTimestampAndOrder) {
    video_utils::HiddenFrames hidden;
    const auto send = [&](const int64_t pts, const bool discard) {
        AVPacket packet{};
        packet.pts = pts;
        packet.flags = discard ? AV_PKT_FLAG_DISCARD : 0;
        hidden.sent(&packet);
    };
    const auto take = [&](const int64_t pts) {
        AVFrame frame{};
        frame.pts = pts;
        frame.best_effort_timestamp = pts;
        return hidden.take(&frame);
    };
    send(0, true);
    send(30, false);
    send(10, true);
    send(20, false);
    // a second edit shows the same packet again
    send(10, false);
    EXPECT_TRUE(take(0));
    EXPECT_TRUE(take(10));
    EXPECT_FALSE(take(10));
    EXPECT_FALSE(take(20));
    EXPECT_FALSE(take(30));
    EXPECT_FALSE(take(40)) << "unknown timestamps stay visible";
}

TEST(DeinterlaceTest, MatchesTheRuleForPlanarAndPackedLayouts) {
    using namespace video_utils;
    Deinterlacer deinterlacer;
    uint32_t state = 99;
    for (const AVPixelFormat format : {AV_PIX_FMT_YUV420P, AV_PIX_FMT_NV12, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_P010LE, AV_PIX_FMT_GRAY8}) {
        const auto* descriptor = av_pix_fmt_desc_get(format);
        for (const auto& [width, height] : {
                 std::pair{162, 90},
                 {16,  16},
                 {17,  5 },
                 {2,   2 },
                 {1,   1 }
        })
            for (const FieldOrder order : {FieldOrder::TopFirst, FieldOrder::BottomFirst}) {
                SCOPED_TRACE(std::format("{} {}x{} {}", descriptor->name, width, height, order == FieldOrder::TopFirst ? "top" : "bottom"));
                AVFramePtr frame(av_frame_alloc());
                frame->format = format;
                frame->width = width;
                frame->height = height;
                frame->pts = 1234;
                frame->flags |= AV_FRAME_FLAG_INTERLACED | (order == FieldOrder::TopFirst ? AV_FRAME_FLAG_TOP_FIELD_FIRST : 0);
                ASSERT_GE(av_frame_get_buffer(frame.get(), 0), 0);
                const auto position = [&](const AVFrame* image, const int component, const int x, const int y) {
                    const auto& layout = descriptor->comp[component];
                    return image->data[layout.plane] + (static_cast<ptrdiff_t>(y) * image->linesize[layout.plane]) + (static_cast<ptrdiff_t>(x) * layout.step) + layout.offset;
                };
                const auto sample = [&](const AVFrame* image, const int component, const int x, const int y) {
                    const uint8_t* bytes = position(image, component, x, y);
                    const auto& layout = descriptor->comp[component];
                    return layout.depth == 8 ? static_cast<int>(bytes[0]) : (bytes[0] | (bytes[1] << 8)) >> layout.shift;
                };
                const auto componentSize = [&](const int component) {
                    const bool chroma = component > 0;
                    return std::pair{AV_CEIL_RSHIFT(width, chroma ? descriptor->log2_chroma_w : 0), AV_CEIL_RSHIFT(height, chroma ? descriptor->log2_chroma_h : 0)};
                };
                for (int component = 0; component < descriptor->nb_components; ++component) {
                    const auto [columns, rows] = componentSize(component);
                    const auto& layout = descriptor->comp[component];
                    for (int y = 0; y < rows; ++y)
                        for (int x = 0; x < columns; ++x) {
                            state = (state * 1664525u) + 1013904223u;
                            // calm and combed areas give every blend weight
                            const int value = ((x * 4) + (y * 3) + ((y & 1) * (x / 3)) + static_cast<int>(state >> 28)) & 255;
                            const int stored = ((value << (layout.depth - 8)) | static_cast<int>((state >> 20) & ((1u << (layout.depth - 8)) - 1))) << layout.shift;
                            uint8_t* bytes = position(frame.get(), component, x, y);
                            bytes[0] = static_cast<uint8_t>(stored);
                            if (layout.depth > 8)
                                bytes[1] = static_cast<uint8_t>(stored >> 8);
                        }
                }
                const AVFramePtr woven(av_frame_clone(frame.get()));
                const uint8_t* const wovenData = woven->data[0];
                ASSERT_TRUE(deinterlacer.apply(frame));
                EXPECT_NE(frame->data[0], wovenData) << "the decoder still reads its own frame";
                EXPECT_EQ(fieldOrder(frame.get()), FieldOrder::Progressive);
                EXPECT_EQ(frame->pts, 1234);
                int wrong = 0;
                for (int component = 0; component < descriptor->nb_components; ++component) {
                    const auto [columns, rows] = componentSize(component);
                    const auto source = [&](const int x, const int y) { return sample(woven.get(), component, x, y); };
                    for (int y = 0; y < rows; ++y)
                        for (int x = 0; x < columns; ++x) {
                            const bool rebuilt = (y & 1) == rebuiltRowParity(order);
                            const int expected = rebuilt ? deinterlacedSample(source, x, y, columns, rows, descriptor->comp[component].depth) : source(x, y);
                            wrong += sample(frame.get(), component, x, y) != expected;
                        }
                }
                EXPECT_EQ(wrong, 0);
            }
    }
    AVFramePtr unsupported(av_frame_alloc());
    unsupported->format = AV_PIX_FMT_MONOBLACK;
    unsupported->width = unsupported->height = 16;
    ASSERT_GE(av_frame_get_buffer(unsupported.get(), 0), 0);
    EXPECT_FALSE(deinterlacer.apply(unsupported));
}

#if defined(_USE_OPENCL_)
TEST(DeinterlaceTest, OpenCLKernelMatchesTheRule) {
    using namespace video_utils;
    constexpr int width = 163, height = 91;
    constexpr size_t offset = 320;
    std::vector<uint8_t> packed(offset + static_cast<size_t>(width) * height);
    uint32_t state = 7;
    for (size_t i = 0; i < packed.size(); ++i) {
        state = (state * 1664525u) + 1013904223u;
        const int x = static_cast<int>(i % width), y = static_cast<int>(i / width);
        packed[i] = static_cast<uint8_t>((x * 4) + (y * 3) + ((y & 1) * (x / 3)) + (state >> 28));
    }
    const auto sample = [&](const int x, const int y) { return static_cast<int>(packed[offset + (static_cast<size_t>(y) * width) + x]); };
    forEachDevice([&](const std::string& device) {
        auto& manager = OclQueueManager::getInstance();
        const OclArray<uint8_t> source(static_cast<int>(packed.size()), manager.getQueueRaw());
        const OclArray<uint8_t> output(static_cast<int>(packed.size()), manager.getQueueRaw());
        manager.getQueue().enqueueWriteBuffer(source.clBuffer(), CL_TRUE, 0, packed.size(), packed.data());
        for (const FieldOrder order : {FieldOrder::TopFirst, FieldOrder::BottomFirst}) {
            cl_utils::launchDeinterlacePlane(source.clBuffer(), output.clBuffer(), offset, width, height, rebuiltRowParity(order), manager.getQueue());
            std::vector<uint8_t> actual(packed.size());
            manager.getQueue().enqueueReadBuffer(output.clBuffer(), CL_TRUE, 0, actual.size(), actual.data());
            int wrong = 0;
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x) {
                    const int expected = (y & 1) == rebuiltRowParity(order) ? deinterlacedSample(sample, x, y, width, height, 8) : sample(x, y);
                    wrong += actual[offset + (static_cast<size_t>(y) * width) + x] != expected;
                }
            EXPECT_EQ(wrong, 0) << device;
        }
    });
}
#endif

TEST(VideoMuxTest, CopiesMatroskaAttachmentsAndDropsThemForMp4) {
    auto input = std::unique_ptr<AVFormatContext, decltype(&avformat_free_context)>(avformat_alloc_context(), avformat_free_context);
    ASSERT_NE(input, nullptr);
    AVStream* attachment = avformat_new_stream(input.get(), nullptr);
    ASSERT_NE(attachment, nullptr);
    attachment->codecpar->codec_type = AVMEDIA_TYPE_ATTACHMENT;
    attachment->codecpar->codec_id = AV_CODEC_ID_TTF;
    av_dict_set(&attachment->metadata, "filename", "font.ttf", 0);
    av_dict_set(&attachment->metadata, "mimetype", "application/x-truetype-font", 0);

    for (const char* extension : {"mkv", "mp4"}) {
        AVFormatContext* rawOutput = nullptr;
        ASSERT_EQ(avformat_alloc_output_context2(&rawOutput, nullptr, nullptr, (std::string("test.") + extension).c_str()), 0);
        auto output = std::unique_ptr<AVFormatContext, decltype(&avformat_free_context)>(rawOutput, avformat_free_context);
        video_utils::AuxiliaryMux mux;
        video_utils::AuxiliaryMuxSetup setup;
        setup.input = input.get();
        setup.output = output.get();
        setup.outputPath = std::string("test.") + extension;
        std::string error;
        ASSERT_TRUE(mux.configure(setup, error)) << error;
        if (std::string_view(extension) == "mkv") {
            ASSERT_EQ(output->nb_streams, 1u);
            EXPECT_EQ(output->streams[0]->codecpar->codec_id, AV_CODEC_ID_TTF);
            EXPECT_STREQ(av_dict_get(output->streams[0]->metadata, "filename", nullptr, 0)->value, "font.ttf");
        } else {
            EXPECT_EQ(output->nb_streams, 0u);
        }
    }
}

TEST(VideoMuxTest, DropsOnlyStaleReencodedStreamTags) {
    video_utils::OptionDict tags;
    video_utils::dropReencodedStreamTags(tags.ptr());
    EXPECT_EQ(tags.get(), nullptr);
    const char* stale[]{
        "bps", "DURATION", "NUMBER_OF_FRAMES", "NUMBER_OF_BYTES", "_STATISTICS_WRITING_APP", "_STATISTICS_WRITING_DATE_UTC", "_STATISTICS_TAGS", "ENCODER", "BpS-eng", "duration-jpn", "ENCODER-fra"};
    const char* preserved[]{"title", "language", "comment", "BPS_custom", "DURATION_HINT", "ENCODER_SETTINGS"};
    for (const char* key : stale)
        ASSERT_EQ(av_dict_set(tags.ptr(), key, "stale", 0), 0);
    for (const char* key : preserved)
        ASSERT_EQ(av_dict_set(tags.ptr(), key, "keep", 0), 0);
    video_utils::dropReencodedStreamTags(tags.ptr());
    for (const char* key : stale)
        EXPECT_EQ(av_dict_get(tags.get(), key, nullptr, 0), nullptr) << key;
    for (const char* key : preserved) {
        const auto* entry = av_dict_get(tags.get(), key, nullptr, 0);
        ASSERT_NE(entry, nullptr) << key;
        EXPECT_STREQ(entry->value, "keep") << key;
    }
}

TEST(VideoMuxTest, RemuxedTracksKeepTheirSourceStatistics) {
    auto input = std::unique_ptr<AVFormatContext, decltype(&avformat_free_context)>(avformat_alloc_context(), avformat_free_context);
    ASSERT_NE(input, nullptr);
    for (const auto codec : {AV_CODEC_ID_FLAC, AV_CODEC_ID_SUBRIP}) {
        AVStream* stream = avformat_new_stream(input.get(), nullptr);
        ASSERT_NE(stream, nullptr);
        stream->codecpar->codec_type = codec == AV_CODEC_ID_FLAC ? AVMEDIA_TYPE_AUDIO : AVMEDIA_TYPE_SUBTITLE;
        stream->codecpar->codec_id = codec;
        ASSERT_EQ(av_dict_set(&stream->metadata, "BPS-eng", "12345", 0), 0);
        ASSERT_EQ(av_dict_set(&stream->metadata, "ENCODER", "original", 0), 0);
    }
    AVFormatContext* rawOutput = nullptr;
    ASSERT_EQ(avformat_alloc_output_context2(&rawOutput, nullptr, nullptr, "test.mkv"), 0);
    auto output = std::unique_ptr<AVFormatContext, decltype(&avformat_free_context)>(rawOutput, avformat_free_context);
    video_utils::AuxiliaryMux mux;
    video_utils::AuxiliaryMuxSetup setup;
    setup.input = input.get();
    setup.output = output.get();
    setup.outputPath = "test.mkv";
    std::string error;
    ASSERT_TRUE(mux.configure(setup, error)) << error;
    ASSERT_EQ(output->nb_streams, 2u);
    for (unsigned index = 0; index < output->nb_streams; ++index) {
        const auto* tags = output->streams[index]->metadata;
        ASSERT_NE(av_dict_get(tags, "BPS-eng", nullptr, 0), nullptr);
        EXPECT_STREQ(av_dict_get(tags, "BPS-eng", nullptr, 0)->value, "12345");
        ASSERT_NE(av_dict_get(tags, "ENCODER", nullptr, 0), nullptr);
        EXPECT_STREQ(av_dict_get(tags, "ENCODER", nullptr, 0)->value, "original");
    }
}

// MP4 cannot store SubRip, the events are converted to mov_text. Events that cannot be converted
// are dropped with one log line per stream and the others go on
TEST(VideoMuxTest, ConvertsTextSubtitlesAndDropsEventsItCannotConvert) {
    auto input = std::unique_ptr<AVFormatContext, decltype(&avformat_free_context)>(avformat_alloc_context(), avformat_free_context);
    ASSERT_NE(input, nullptr);
    AVStream* subtitles = avformat_new_stream(input.get(), nullptr);
    ASSERT_NE(subtitles, nullptr);
    subtitles->codecpar->codec_type = AVMEDIA_TYPE_SUBTITLE;
    subtitles->codecpar->codec_id = AV_CODEC_ID_SUBRIP;
    subtitles->time_base = AVRational{1, 1000};
    ASSERT_EQ(av_dict_set(&subtitles->metadata, "BPS-eng", "12345", 0), 0);
    ASSERT_EQ(av_dict_set(&subtitles->metadata, "ENCODER", "original subtitle encoder", 0), 0);
    ASSERT_EQ(av_dict_set(&subtitles->metadata, "title", "Keep subtitles", 0), 0);

    AVFormatContext* rawOutput = nullptr;
    ASSERT_EQ(avformat_alloc_output_context2(&rawOutput, nullptr, nullptr, "test.mp4"), 0);
    auto output = std::unique_ptr<AVFormatContext, decltype(&avformat_free_context)>(rawOutput, avformat_free_context);
    std::vector<int> emittedSizes;
    std::vector<std::string> logLines;
    video_utils::AuxiliaryMux mux;
    video_utils::AuxiliaryMuxSetup setup;
    setup.input = input.get();
    setup.output = output.get();
    setup.outputPath = "test.mp4";
    setup.videoWidth = 1280;
    setup.videoHeight = 720;
    setup.log = [&logLines](const std::string& line) { logLines.push_back(line); };
    setup.sink = [&emittedSizes](AVPacket* packet) {
        emittedSizes.push_back(packet->size);
        return true;
    };
    std::string error;
    ASSERT_TRUE(mux.configure(setup, error)) << error;
    ASSERT_EQ(output->nb_streams, 1u);
    EXPECT_EQ(output->streams[0]->codecpar->codec_id, AV_CODEC_ID_MOV_TEXT);
    const auto* tags = output->streams[0]->metadata;
    EXPECT_EQ(av_dict_get(tags, "BPS-eng", nullptr, 0), nullptr);
    EXPECT_EQ(av_dict_get(tags, "ENCODER", nullptr, 0), nullptr);
    ASSERT_NE(av_dict_get(tags, "title", nullptr, 0), nullptr);
    EXPECT_STREQ(av_dict_get(tags, "title", nullptr, 0)->value, "Keep subtitles");
    EXPECT_NE(av_dict_get(subtitles->metadata, "BPS-eng", nullptr, 0), nullptr);

    const auto route = [&mux, &error](const std::string& text, const int64_t pts) {
        video_utils::AVPacketPtr packet(av_packet_alloc());
        if (!packet || av_new_packet(packet.get(), static_cast<int>(text.size())) < 0)
            return false;
        std::memcpy(packet->data, text.data(), text.size());
        packet->stream_index = 0;
        packet->pts = pts;
        packet->dts = pts;
        packet->duration = 1000;
        error.clear();
        return mux.routePacket(packet.get(), error);
    };
    ASSERT_TRUE(route("Hello subtitles", 0)) << error;
    ASSERT_EQ(emittedSizes.size(), 1u);
    const size_t setupLogLines = logLines.size();

    // mov_text stores at most 64 KiB per event: bigger events are dropped, logged once, and the next event still converts
    EXPECT_TRUE(route(std::string(100000, 'x'), 2000)) << error;
    EXPECT_TRUE(route(std::string(100000, 'y'), 3000)) << error;
    EXPECT_EQ(emittedSizes.size(), 1u);
    ASSERT_EQ(logLines.size(), setupLogLines + 1);
    EXPECT_NE(logLines.back().find("dropped"), std::string::npos) << logLines.back();
    ASSERT_TRUE(route("After the dropped events", 3500)) << error;
    EXPECT_EQ(emittedSizes.size(), 2u);

    // a failing output (sink) must fail the call
    mux.setSink([](AVPacket*) { return false; });
    EXPECT_FALSE(route("Another event", 4000));
    EXPECT_FALSE(error.empty());
}

// encoder option parsing keeps codec options separate from pipeline-owned settings
TEST(EncodeOptionsTest, ExtractsTheEncoderAndForwardsTheRest) {
    const video_utils::ParsedEncodeOptions parsed = video_utils::parseEncodeOptions("-c:v libx265 -preset fast -crf 23");
    EXPECT_EQ(parsed.codecName, "libx265");
    EXPECT_EQ(dictValue(parsed, "preset"), "fast");
    EXPECT_EQ(dictValue(parsed, "crf"), "23");
}

TEST(EncodeOptionsTest, KeepsNegativeAndFractionalValuesAsValues) {
    const video_utils::ParsedEncodeOptions parsed = video_utils::parseEncodeOptions("-c:v libx265 -b:v 0 -qcomp -0.5 -rc-lookahead -1");
    EXPECT_EQ(parsed.codecName, "libx265");
    EXPECT_EQ(dictValue(parsed, "qcomp"), "-0.5");
    EXPECT_EQ(dictValue(parsed, "rc-lookahead"), "-1");
}

TEST(EncodeOptionsTest, IgnoresOptionsThePipelineOwns) {
    const video_utils::ParsedEncodeOptions parsed = video_utils::parseEncodeOptions("-c:v libx265 -map 0 -pix_fmt yuv444p -c:a aac");
    EXPECT_EQ(parsed.codecName, "libx265");
    EXPECT_EQ(dictValue(parsed, "pix_fmt"), "") << "pixel format is chosen by the pipeline, not the user";
    EXPECT_EQ(dictValue(parsed, "map"), "");
    EXPECT_FALSE(parsed.ignored.empty());
}

TEST(EncodeOptionsTest, CannotDisableTheMuxInterleaveLimit) {
    const auto parsed = video_utils::parseEncodeOptions("-c:v libx264 -max_interleave_delta 0");
    EXPECT_EQ(dictValue(parsed, "max_interleave_delta"), "");
    EXPECT_EQ(parsed.ignored, std::vector<std::string>{"-max_interleave_delta"});
}

TEST(EncodeOptionsTest, FlagsColourOptionsThatClashWithTheSourceMetadata) {
    const video_utils::ParsedEncodeOptions parsed = video_utils::parseEncodeOptions("-c:v libx265 -color_range pc");
    EXPECT_EQ(parsed.overrides.size(), 1U);
}

TEST(EncodeOptionsTest, DropsTrailingFlagsThatHaveNoValue) {
    const video_utils::ParsedEncodeOptions parsed = video_utils::parseEncodeOptions("-c:v libx265 -preset");
    EXPECT_EQ(parsed.codecName, "libx265");
    EXPECT_EQ(parsed.valueless.size(), 1U);
}

TEST(EncodeOptionsTest, RespectsQuotedValues) {
    const video_utils::ParsedEncodeOptions parsed = video_utils::parseEncodeOptions("-c:v libx265 -x265-params \"keyint=50:min-keyint=50\"");
    EXPECT_EQ(dictValue(parsed, "x265-params"), "keyint=50:min-keyint=50");
    EXPECT_EQ(dictValue(video_utils::parseEncodeOptions("-flags '-loop'"), "flags"), "-loop");
    EXPECT_THROW(video_utils::parseEncodeOptions("-preset 'fast"), std::invalid_argument);
}

TEST(EncodeOptionsTest, ParsesBothNumericAndFourCcCodecTags) {
    EXPECT_EQ(video_utils::parseEncodeOptions("-c:v libx265 -tag:v hvc1").codecTag, "hvc1");
    EXPECT_EQ(video_utils::codecTagFromString("hvc1"), 0x31637668U); // little endian 'h','v','c','1'
    EXPECT_EQ(video_utils::codecTagFromString("0x31637668"), 0x31637668U);
}

TEST(EncodeOptionsTest, AppliesX265ThreadDefaultsWhenBudgeted) {
    auto parsed = video_utils::parseEncodeOptions("-c:v libx265");
    video_utils::applyX265ThreadDefaults(parsed, 0);
    EXPECT_EQ(dictValue(parsed, "x265-params"), "");
    video_utils::applyX265ThreadDefaults(parsed, 2);
    EXPECT_EQ(dictValue(parsed, "x265-params"), "pools=2:frame-threads=1");
}

TEST(EncodeOptionsTest, PreservesExplicitX265ThreadOptions) {
    auto parsed = video_utils::parseEncodeOptions("-c:v libx265 -x265-params \"crf=20: numa-pools=none\"");
    video_utils::applyX265ThreadDefaults(parsed, 2);
    EXPECT_EQ(dictValue(parsed, "x265-params"), "crf=20:numa-pools=none:frame-threads=1");

    parsed = video_utils::parseEncodeOptions("-c:v libx265 -threads 4");
    video_utils::applyX265ThreadDefaults(parsed, 2);
    EXPECT_EQ(dictValue(parsed, "threads"), "4");
    EXPECT_EQ(dictValue(parsed, "x265-params"), "pools=2");

    parsed = video_utils::parseEncodeOptions("-c:v libx265 -x265-params \"--numa_pools=none:frame_threads=3\"");
    video_utils::applyX265ThreadDefaults(parsed, 2);
    EXPECT_EQ(dictValue(parsed, "x265-params"), "--numa_pools=none:frame_threads=3");
}

TEST(EncodeOptionsTest, LeavesAv1OptionsToTheirEncoder) {
    auto parsed = video_utils::parseEncodeOptions("-c:v libsvtav1 -svtav1-params lp=2");
    video_utils::applyX265ThreadDefaults(parsed, 2);
    EXPECT_EQ(dictValue(parsed, "svtav1-params"), "lp=2");
    EXPECT_EQ(av_dict_count(parsed.dictionary.get()), 1);
}

// the UI benchmark and batch workers: images are preloaded on another thread (on the GPU backends they are uploaded on the compute stream)
// while the session embeds and detects (CUDA records its graphs meanwhile). Every run must work, the next one on a new thread too
TEST(WatermarkThreadingTest, EmbedsAndDetectsWhileAnotherThreadPreloadsImages) {
    for (int run = 0; run < 2; ++run) {
        std::string error;
        std::thread worker([&] {
            if (!initializeEnvironment(0)) {
                error = "no device";
                return;
            }
            const int device = getCurrentDeviceIndex();
            // a small image keeps the other thread uploading all the time
            std::atomic<bool> stop = false;
            std::future<void> preloads = std::async(std::launch::async, [&] {
                while (!stop)
                    preloadImageFromDisk("samples/images/18x18.png", device, false);
            });
            try {
                ImageHandle session = createImageSession(defaultPassword, defaultP, defaultPsnr);
                loadImage(session.get(), colorImage.string());
                // every p change records new graphs
                for (int round = 0; round < 5; ++round) {
                    for (const int p : {3, 5, 7, 9}) {
                        updateSessionParams(session.get(), p, defaultPsnr);
                        embedImage(session.get());
                        finish();
                        prepareDetectionImage(session.get());
                        detectEmbeddedBuffer(session.get());
                    }
                }
            } catch (const std::exception& e) { error = e.what(); }
            stop = true;
            try {
                preloads.get();
            } catch (const std::exception& e) {
                if (error.empty())
                    error = e.what();
            }
        });
        worker.join();
        EXPECT_EQ(error, "") << "run " << run;
    }
}

TEST_F(WatermarkTest, NullUpdateSessionParamsThrows) { EXPECT_THROW(updateSessionParams(nullptr, 3, 40.0f), std::runtime_error); }

TEST_F(WatermarkTest, RejectsAlphaToBmpOrJpegTwoChannelPngAndMissingFilenameExtension) {
    // 16x16 RGBA PNG: saving to PNG succeeds while BMP and JPEG reject alpha cleanly
    png_image rgba{};
    rgba.version = PNG_IMAGE_VERSION;
    rgba.width = 16;
    rgba.height = 16;
    rgba.format = PNG_FORMAT_RGBA;
    std::vector<uint8_t> rgbaPixels(16 * 16 * 4);
    for (size_t i = 0; i < rgbaPixels.size(); ++i)
        rgbaPixels[i] = static_cast<uint8_t>((i * 37 + 11) % 256);
    const fs::path rgbaInput = tempDir / "rgba_input.png";
    ASSERT_NE(png_image_write_to_file(&rgba, rgbaInput.string().c_str(), 0, rgbaPixels.data(), 0, nullptr), 0);

    loadImage(session.get(), rgbaInput.string());
    embedImage(session.get());
    EXPECT_THROW(saveImage(session.get(), (tempDir / "alpha_out.jpg").string()), std::runtime_error);
    EXPECT_THROW(saveImage(session.get(), (tempDir / "alpha_out.jpeg").string()), std::runtime_error);
    EXPECT_THROW(saveImage(session.get(), (tempDir / "alpha_out.bmp").string()), std::runtime_error);
    EXPECT_NO_THROW(saveImage(session.get(), (tempDir / "alpha_out.png").string()));
    EXPECT_TRUE(fs::exists(tempDir / "alpha_outW_ME.png"));

    // 16x16 2-channel Gray+Alpha PNG should fail with clear format message
    png_image ga{};
    ga.version = PNG_IMAGE_VERSION;
    ga.width = 16;
    ga.height = 16;
    ga.format = PNG_FORMAT_GA;
    std::vector<uint8_t> gaPixels(16 * 16 * 2, 128);
    const fs::path gaInput = tempDir / "gray_alpha.png";
    ASSERT_NE(png_image_write_to_file(&ga, gaInput.string().c_str(), 0, gaPixels.data(), 0, nullptr), 0);
    try {
        loadImage(session.get(), gaInput.string());
        FAIL() << "Expected exception for 2-channel grayscale+alpha image";
    } catch (const std::runtime_error& error) { EXPECT_NE(std::string_view(error.what()).find("2-channel"), std::string_view::npos) << error.what(); }

    // parent folder containing a dot must not be treated as the filename extension
    const fs::path dottedDir = tempDir / "folder.v1";
    fs::create_directories(dottedDir);
    const fs::path bmpInput = dottedDir / "sample.bmp";
    writeNoiseBmp(bmpInput, 16, 16);
    loadImage(session.get(), bmpInput.string());
    embedImage(session.get());
    EXPECT_THROW(saveImage(session.get(), (dottedDir / "noext").string()), std::runtime_error);
    EXPECT_NO_THROW(saveImage(session.get(), (dottedDir / "valid.png").string()));
    EXPECT_TRUE(fs::exists(dottedDir / "validW_ME.png"));
}

TEST(EncodeOptionsTest, SupportsStreamZeroVcodecAndOtherStreamFilters) {
    const auto parsed = video_utils::parseEncodeOptions("-c:v:0 libx265 -b:v:0 4M -acodec aac -an -sn -dn -vn");
    EXPECT_EQ(parsed.codecName, "libx265");
    EXPECT_EQ(dictValue(parsed, "b"), "4M");
    EXPECT_EQ(parsed.ignored, (std::vector<std::string>{"-acodec", "-an", "-sn", "-dn", "-vn"}));
    EXPECT_EQ(video_utils::parseEncodeOptions("-vcodec h264").codecName, "h264");
}

TEST(VideoObserverTest, AcceptsWhitespaceOnlyHardwareEncoderOptions) {
#if defined(_USE_GPU_)
    EXPECT_NO_THROW(validateVideoEncoderOptions("   \t\n ", true));
#else
    EXPECT_THROW(validateVideoEncoderOptions("   \t\n ", true), std::invalid_argument);
#endif
}

TEST(VideoObserverTest, LibavWorkerLogsFollowCodecOwnersAcrossScopes) {
    using namespace video_utils;
    struct LogObserver : VideoObserver {
        std::vector<std::string> lines;
        void onLog(const std::string& text) override { lines.push_back(text); }
    } first, second;
    VideoSession firstSession, secondSession;
    firstSession.settings.observer = &first;
    secondSession.settings.observer = &second;
    AVCodecContextPtr firstCodec(avcodec_alloc_context3(nullptr)), secondCodec(avcodec_alloc_context3(nullptr)), workerCodec(avcodec_alloc_context3(nullptr));
    ASSERT_TRUE(firstCodec && secondCodec && workerCodec);
    {
        const LibavLogScope scope(&firstSession);
        attachLibavLog(firstCodec.get());
    }
    workerCodec->opaque = firstCodec->opaque;
    struct ChildLogContext {
        const AVClass* type;
        AVCodecContext* parent;
    };
    AVClass childType{};
    childType.class_name = "child";
    childType.item_name = [](void*) { return "child"; };
    childType.version = LIBAVUTIL_VERSION_INT;
    childType.parent_log_context_offset = offsetof(ChildLogContext, parent);
    ChildLogContext child{&childType, workerCodec.get()};
    {
        const LibavLogScope firstScope(&firstSession);
        {
            const LibavLogScope secondScope(&secondSession);
            attachLibavLog(secondCodec.get());
            std::thread worker([&] {
                av_log(workerCodec.get(), AV_LOG_WARNING, "first fragment");
                av_log(secondCodec.get(), AV_LOG_WARNING, "second message\n");
                av_log(workerCodec.get(), AV_LOG_WARNING, "first tail\n");
                // text of a file with terminal escape codes
                av_log(&child, AV_LOG_WARNING, "first \x1b[2Jchild context\n");
            });
            worker.join();
            av_log(firstCodec.get(), AV_LOG_ERROR, "first context wins over thread scope\n");
            av_log(nullptr, AV_LOG_WARNING, "second thread scope\n");
        }
        std::thread encoder([&] {
            const LibavLogScope sameSession(&firstSession);
            av_log(workerCodec.get(), AV_LOG_WARNING, "first encoder thread\n");
        });
        encoder.join();
        const std::string longMessage(2048, 'x');
        av_log(nullptr, AV_LOG_WARNING, "first long %s %d\n", longMessage.c_str(), 42);
    }
    const auto contains = [](const auto& lines, const std::string& text) { return std::ranges::any_of(lines, [&](const auto& line) { return line.find(text) != std::string::npos; }); };
    ASSERT_EQ(first.lines.size(), 6u);
    EXPECT_TRUE(contains(first.lines, "first fragment"));
    EXPECT_TRUE(contains(first.lines, "first tail"));
    EXPECT_TRUE(contains(first.lines, "first [2Jchild context"));
    EXPECT_TRUE(contains(first.lines, "first context wins"));
    EXPECT_TRUE(contains(first.lines, "first encoder thread"));
    EXPECT_TRUE(contains(first.lines, "first long " + std::string(2048, 'x') + " 42"));
    EXPECT_FALSE(contains(first.lines, "second"));
    ASSERT_EQ(second.lines.size(), 2u);
    EXPECT_TRUE(contains(second.lines, "second message"));
    EXPECT_TRUE(contains(second.lines, "second thread scope"));
    EXPECT_FALSE(contains(second.lines, "first"));
    testing::internal::CaptureStderr();
    av_log(firstCodec.get(), AV_LOG_WARNING, "retired session goes to stderr\n");
    EXPECT_NE(testing::internal::GetCapturedStderr().find("retired session goes to stderr"), std::string::npos);
    EXPECT_EQ(first.lines.size(), 6u);
}

TEST(VideoObserverTest, LibavWarningsCannotUnwindThroughCodecFrames) {
    struct ThrowingLogObserver : VideoObserver {
        void onLog(const std::string&) override { throw std::runtime_error("Observer log failure"); }
    } observer;
    VideoSession session;
    session.settings.observer = &observer;
    const video_utils::LibavLogScope scope(&session);
    EXPECT_NO_THROW(av_log(nullptr, AV_LOG_WARNING, "warning with throwing observer\n"));
}

TEST_F(WatermarkTest, ForwardsWarningsFromFfmpegDecoderThreads) {
    struct DecoderLogObserver : VideoObserver {
        const std::thread::id caller = std::this_thread::get_id();
        std::atomic<int> workerWarnings = 0;
        void onLog(const std::string& text) override {
            if (text.find("decoder worker warning") != std::string::npos && std::this_thread::get_id() != caller)
                ++workerWarnings;
        }
    } observer;
    const auto input = tempDir / "threaded-decoder.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true);
    auto settings = makeVideoSettings(input.string());
    settings.useHwDecoder = false;
    settings.cpuThreads = 4;
    settings.observer = &observer;
    auto video = initVideo(settings);
    ASSERT_TRUE(video->inputDecoderCtx->active_thread_type & FF_THREAD_FRAME);
    video->inputDecoderCtx->get_buffer2 = [](AVCodecContext* context, AVFrame* frame, const int flags) {
        av_log(context, AV_LOG_WARNING, "decoder worker warning\n");
        return avcodec_default_get_buffer2(context, frame, flags);
    };
    EXPECT_EQ(detectVideo(video.get()), 100);
    EXPECT_GT(observer.workerWarnings.load(), 0);
}

TEST(VideoObserverTest, IgnoresInvalidTimeBaseInProgressReports) {
    VideoSession session;
    RecordingVideoObserver observer;
    session.settings.observer = &observer;
    session.inputFormatCtx.reset(avformat_alloc_context());
    ASSERT_TRUE(session.inputFormatCtx);
    session.inputFormatCtx->duration = AV_NOPTS_VALUE;
    AVStream* stream = avformat_new_stream(session.inputFormatCtx.get(), nullptr);
    ASSERT_NE(stream, nullptr);
    stream->codecpar->width = 320;
    stream->codecpar->height = 180;
    stream->codecpar->format = AV_PIX_FMT_YUV420P;
    stream->codecpar->codec_id = AV_CODEC_ID_H264;
    stream->time_base = {0, 1};
    stream->duration = 1000;
    session.videoStream = stream;
    session.inputDecoderCtx.reset(avcodec_alloc_context3(nullptr));
    ASSERT_TRUE(session.inputDecoderCtx);
    video_utils::AVFramePtr frame(av_frame_alloc());
    ASSERT_TRUE(frame);
    frame->pts = frame->best_effort_timestamp = 10;
    frame->duration = 1;
    video_utils::reportProgress(&session, VideoState::Processing, true, frame.get());
    ASSERT_FALSE(observer.updates.empty());
    EXPECT_LT(observer.updates.back().fraction, 0.0);
    EXPECT_EQ(observer.updates.back().source.find("inf"), std::string::npos);
    EXPECT_EQ(observer.updates.back().source.find("nan"), std::string::npos);
}

TEST_F(WatermarkTest, DetectsMidStreamColorChangesAndAllowsEquivalent601) {
    using namespace video_utils;
    const auto writeTsSegment = [](const fs::path& path, const char* encoderName, const AVPixelFormat format, const AVColorSpace space, const AVColorPrimaries primaries,
                                    const AVColorTransferCharacteristic transfer, const AVColorRange range) {
        AVFormatContext* rawOutput = nullptr;
        checkAv(avformat_alloc_output_context2(&rawOutput, nullptr, "mpegts", path.string().c_str()), "Allocate TS muxer");
        AVOutputFormatContextPtr output(rawOutput);
        const AVCodec* codec = avcodec_find_encoder_by_name(encoderName);
        ASSERT_NE(codec, nullptr) << encoderName;
        AVCodecContextPtr encoder(avcodec_alloc_context3(codec));
        ASSERT_TRUE(encoder);
        encoder->width = 128;
        encoder->height = 128;
        encoder->time_base = {1, 25};
        encoder->framerate = {25, 1};
        encoder->pix_fmt = format;
        encoder->colorspace = space;
        encoder->color_primaries = primaries;
        encoder->color_trc = transfer;
        encoder->color_range = range;
        AVDictionary* opts = nullptr;
        av_dict_set(&opts, "preset", "ultrafast", 0);
        if (std::string_view(encoderName) == "libx265")
            av_dict_set(&opts, "x265-params", "pools=1:frame-threads=1:log-level=error", 0);
        const int openStatus = avcodec_open2(encoder.get(), codec, &opts);
        av_dict_free(&opts);
        checkAv(openStatus, "Open TS segment encoder");
        AVStream* stream = avformat_new_stream(output.get(), nullptr);
        ASSERT_NE(stream, nullptr);
        stream->time_base = encoder->time_base;
        stream->avg_frame_rate = encoder->framerate;
        checkAv(avcodec_parameters_from_context(stream->codecpar, encoder.get()), "Copy TS segment params");
        checkAv(avio_open(&output->pb, path.string().c_str(), AVIO_FLAG_WRITE), "Open TS segment output");
        checkAv(avformat_write_header(output.get(), nullptr), "Write TS segment header");
        AVFramePtr frame(av_frame_alloc());
        AVPacketPtr packet(av_packet_alloc());
        ASSERT_TRUE(frame && packet);
        frame->format = format;
        frame->width = encoder->width;
        frame->height = encoder->height;
        frame->colorspace = space;
        frame->color_primaries = primaries;
        frame->color_trc = transfer;
        frame->color_range = range;
        checkAv(av_frame_get_buffer(frame.get(), 32), "Allocate TS segment frame");
        const auto drain = [&] {
            int status;
            while ((status = avcodec_receive_packet(encoder.get(), packet.get())) >= 0) {
                av_packet_rescale_ts(packet.get(), encoder->time_base, stream->time_base);
                packet->stream_index = stream->index;
                checkAv(av_interleaved_write_frame(output.get(), packet.get()), "Write TS packet");
            }
            if (status != AVERROR_EOF && status != AVERROR(EAGAIN))
                checkAv(status, "Drain TS encoder");
        };
        for (int i = 0; i < 6; ++i) {
            checkAv(av_frame_make_writable(frame.get()), "Make TS frame writable");
            frame->pts = i;
            std::fill_n(frame->data[0], static_cast<size_t>(frame->linesize[0]) * frame->height, range == AVCOL_RANGE_JPEG ? 180 : 100);
            checkAv(avcodec_send_frame(encoder.get(), frame.get()), "Encode TS frame");
            drain();
        }
        checkAv(avcodec_send_frame(encoder.get(), nullptr), "Flush TS encoder");
        drain();
        checkAv(av_write_trailer(output.get()), "Write TS trailer");
        checkAv(avio_closep(&output->pb), "Close TS file");
    };
    const auto concatFiles = [](const fs::path& left, const fs::path& right, const fs::path& combined) {
        const auto firstBytes = readBytes(left);
        const auto secondBytes = readBytes(right);
        std::ofstream out(combined, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out.write(reinterpret_cast<const char*>(firstBytes.data()), static_cast<std::streamsize>(firstBytes.size()));
        out.write(reinterpret_cast<const char*>(secondBytes.data()), static_cast<std::streamsize>(secondBytes.size()));
    };

    const fs::path seg709 = tempDir / "seg-709.ts";
    const fs::path seg601 = tempDir / "seg-601.ts";
    const fs::path seg470 = tempDir / "seg-470.ts";
    const fs::path segHevcTv = tempDir / "seg-hevc-tv.ts";
    const fs::path segRangePc = tempDir / "seg-pc.ts";
    const fs::path segPq = tempDir / "seg-pq.ts";
    const fs::path segSdr2020 = tempDir / "seg-sdr2020.ts";
    writeTsSegment(seg709, "libx264", AV_PIX_FMT_YUV420P, AVCOL_SPC_BT709, AVCOL_PRI_BT709, AVCOL_TRC_BT709, AVCOL_RANGE_MPEG);
    writeTsSegment(seg601, "libx264", AV_PIX_FMT_YUV420P, AVCOL_SPC_SMPTE170M, AVCOL_PRI_SMPTE170M, AVCOL_TRC_SMPTE170M, AVCOL_RANGE_MPEG);
    writeTsSegment(seg470, "libx264", AV_PIX_FMT_YUV420P, AVCOL_SPC_BT470BG, AVCOL_PRI_SMPTE170M, AVCOL_TRC_SMPTE170M, AVCOL_RANGE_MPEG);
    // 10-bit keeps the same pixel format across ranges to exercise color range detection directly
    writeTsSegment(segHevcTv, "libx265", AV_PIX_FMT_YUV420P10LE, AVCOL_SPC_BT709, AVCOL_PRI_BT709, AVCOL_TRC_BT709, AVCOL_RANGE_MPEG);
    writeTsSegment(segRangePc, "libx265", AV_PIX_FMT_YUV420P10LE, AVCOL_SPC_BT709, AVCOL_PRI_BT709, AVCOL_TRC_BT709, AVCOL_RANGE_JPEG);
    writeTsSegment(segPq, "libx265", AV_PIX_FMT_YUV420P10LE, AVCOL_SPC_BT2020_NCL, AVCOL_PRI_BT2020, AVCOL_TRC_SMPTE2084, AVCOL_RANGE_MPEG);
    writeTsSegment(segSdr2020, "libx265", AV_PIX_FMT_YUV420P10LE, AVCOL_SPC_BT2020_NCL, AVCOL_PRI_BT2020, AVCOL_TRC_BT709, AVCOL_RANGE_MPEG);

    const fs::path matrixMismatch = tempDir / "color-matrix-change.ts";
    concatFiles(seg709, seg601, matrixMismatch);
    auto settings = makeVideoSettings(matrixMismatch.string());
    settings.useHwDecoder = false;
    auto video = initVideo(settings);
    try {
        detectVideo(video.get());
        FAIL() << "Mid-stream color matrix switch must fail";
    } catch (const std::runtime_error& error) { EXPECT_NE(std::string_view(error.what()).find("color matrix"), std::string_view::npos) << error.what(); }

    const fs::path rangeMismatch = tempDir / "color-range-change.ts";
    concatFiles(segHevcTv, segRangePc, rangeMismatch);
    settings.videoFile = rangeMismatch.string();
    settings.encodeOptions = "-c:v ffv1";
    settings.encodeOutputPath = (tempDir / "color-range-out.mkv").string();
    video = initVideo(settings);
    try {
        embedVideo(video.get());
        FAIL() << "Mid-stream color range switch must fail";
    } catch (const std::runtime_error& error) { EXPECT_NE(std::string_view(error.what()).find("color range"), std::string_view::npos) << error.what(); }
    EXPECT_FALSE(fs::exists(settings.encodeOutputPath));

    const fs::path transferMismatch = tempDir / "color-transfer-change.ts";
    concatFiles(segPq, segSdr2020, transferMismatch);
    settings.videoFile = transferMismatch.string();
    settings.encodeOutputPath = (tempDir / "color-transfer-out.mkv").string();
    video = initVideo(settings);
    try {
        embedVideo(video.get());
        FAIL() << "Mid-stream HDR/SDR transfer switch must fail";
    } catch (const std::runtime_error& error) { EXPECT_NE(std::string_view(error.what()).find("transfer"), std::string_view::npos) << error.what(); }
    EXPECT_FALSE(fs::exists(settings.encodeOutputPath));

    const fs::path equivalent601 = tempDir / "color-601-equivalent.ts";
    concatFiles(seg601, seg470, equivalent601);
    settings.videoFile = equivalent601.string();
    settings.encodeOutputPath.clear();
    video = initVideo(settings);
    EXPECT_EQ(detectVideo(video.get()), 12);
}

TEST_F(WatermarkTest, AllowsHevcConformanceCropWindowThroughStreamShapeWatch) {
    const fs::path input = tempDir / "hevc-crop.mkv";
    const fs::path output = tempDir / "hevc-crop-out.mkv";
    writeVideoFixture(input, false, AVCOL_TRC_BT709, true, "libx265", AV_PIX_FMT_YUV420P, AVCOL_RANGE_MPEG,
        {
            {"preset", "ultrafast"}
    },
        false, {130, 130});
    auto settings = makeVideoSettings(input.string());
    settings.useHwDecoder = false;
    settings.encodeOptions = "-c:v ffv1";
    settings.encodeOutputPath = output.string();
    auto video = initVideo(settings);
    EXPECT_EQ(embedVideo(video.get()), 100);
}

#if defined(_USE_GPU_)
TEST_F(WatermarkTest, HardwareProbeSkipsLeadingInvalidNonKeyPackets) {
    using namespace video_utils;
    const fs::path clean = tempDir / "clean-hevc10.mkv";
    const fs::path cut = tempDir / "cut-hevc10.mkv";
    writeVideoFixture(clean, true, AVCOL_TRC_BT709, true, "libx265", AV_PIX_FMT_YUV420P10LE, AVCOL_RANGE_MPEG,
        {
            {"preset", "ultrafast"}
    },
        false, {320, 180});

    AVFormatContext* rawIn = nullptr;
    checkAv(avformat_open_input(&rawIn, clean.string().c_str(), nullptr, nullptr), "Open clean HEVC fixture");
    AVFormatContextPtr in(rawIn);
    checkAv(avformat_find_stream_info(in.get(), nullptr), "Inspect clean HEVC fixture");
    const int inIdx = av_find_best_stream(in.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    ASSERT_GE(inIdx, 0);

    AVFormatContext* rawOut = nullptr;
    checkAv(avformat_alloc_output_context2(&rawOut, nullptr, "matroska", cut.string().c_str()), "Allocate cut HEVC muxer");
    AVOutputFormatContextPtr out(rawOut);
    AVStream* outStream = avformat_new_stream(out.get(), nullptr);
    ASSERT_NE(outStream, nullptr);
    checkAv(avcodec_parameters_copy(outStream->codecpar, in->streams[inIdx]->codecpar), "Copy HEVC params");
    outStream->time_base = in->streams[inIdx]->time_base;
    checkAv(avio_open(&out->pb, cut.string().c_str(), AVIO_FLAG_WRITE), "Open cut HEVC output");
    checkAv(avformat_write_header(out.get(), nullptr), "Write cut HEVC header");

    AVPacketPtr junk(av_packet_alloc());
    ASSERT_TRUE(junk);
    checkAv(av_new_packet(junk.get(), 16), "Allocate leading non-key packet");
    std::fill_n(junk->data, junk->size, static_cast<uint8_t>(0xff));
    junk->pts = junk->dts = 0;
    junk->duration = 1;
    junk->flags = 0;
    junk->stream_index = outStream->index;
    checkAv(av_interleaved_write_frame(out.get(), junk.get()), "Write leading non-key packet");

    AVPacketPtr pkt(av_packet_alloc());
    ASSERT_TRUE(pkt);
    while (av_read_frame(in.get(), pkt.get()) >= 0) {
        if (pkt->stream_index == inIdx) {
            av_packet_rescale_ts(pkt.get(), in->streams[inIdx]->time_base, outStream->time_base);
            pkt->stream_index = outStream->index;
            if (pkt->pts != AV_NOPTS_VALUE)
                pkt->pts += 1;
            if (pkt->dts != AV_NOPTS_VALUE)
                pkt->dts += 1;
            checkAv(av_interleaved_write_frame(out.get(), pkt.get()), "Remux clean HEVC packet");
        }
        av_packet_unref(pkt.get());
    }
    checkAv(av_write_trailer(out.get()), "Write cut HEVC trailer");
    checkAv(avio_closep(&out->pb), "Close cut HEVC output");

    session.reset();
    const auto devices = getAvailableDevices();
    bool testedHw = false;
    for (size_t deviceIndex = 0; deviceIndex < devices.size(); ++deviceIndex) {
        ASSERT_TRUE(initializeEnvironment(static_cast<int>(deviceIndex)));
        SCOPED_TRACE(devices[deviceIndex]);
        auto cleanSettings = makeVideoSettings(clean.string());
        cleanSettings.useHwDecoder = true;
        auto cleanVideo = initVideo(cleanSettings);
        const bool hwSupported = cleanVideo->useHwDecoder;
        cleanVideo.reset();
        if (!hwSupported)
            continue;
        testedHw = true;
        auto cutSettings = makeVideoSettings(cut.string());
        cutSettings.useHwDecoder = true;
        auto cutVideo = initVideo(cutSettings);
        EXPECT_TRUE(cutVideo->useHwDecoder);
        cutSettings.encodeOptions = "-c:v ffv1";
        cutSettings.encodeOutputPath = (tempDir / std::format("cut-hevc10-out-{}.mkv", deviceIndex)).string();
        auto embedCut = initVideo(cutSettings);
        EXPECT_TRUE(embedCut->useHwDecoder);
        EXPECT_EQ(embedVideo(embedCut.get()), 100);
    }
    if (!testedHw)
        GTEST_SKIP() << "No GPU hardware-decoded 10-bit HEVC";
}
#endif

#include "VideoBatchSchedulerTests.hpp"

#include "ImageBatchTests.hpp"

#include "ImageLoadTests.hpp"

#if defined(_USE_GPU_)
TEST_F(WatermarkTest, VideoBatchRetriesDeviceSpecificEncoderOptions) {
    if (getAvailableDevices().size() < 2 || !avcodec_find_encoder_by_name("h264_mf"))
        GTEST_SKIP() << "Two GPUs and the Media Foundation encoder are required";
    VideoBatchSettings settings;
    settings.accelerateFinal = false;
    settings.video = makeVideoSettings(shortVideoFixture().string());
    settings.video.useHwEncoder = true;
    settings.video.encodeOptions.clear();
    settings.deviceIndices = {0, 1};
    for (const int device : settings.deviceIndices)
        settings.hardwareOptions[device] = "-c:v h264_mf -hw_encoding 0";
    const auto jobs = prepareVideoBatch({settings.video.videoFile}, (tempDir / "retry-encoder").string(), false);
    VideoBatchControl control;
    const auto result = runVideoBatch(settings, jobs, control);
    ASSERT_EQ(result.results.size(), 1u);
    EXPECT_EQ(result.results[0].attempt, 2u);
    EXPECT_NE(result.results[0].detail.find("MF encoding requires"), std::string::npos);
}

TEST_F(WatermarkTest, VideoBatchDoesNotRetryDeterministicMediaErrorsAcrossGpus) {
    if (getAvailableDevices().size() < 2)
        GTEST_SKIP() << "Two GPUs are required";
    struct Observer : VideoBatchObserver {
        int retryingStates = 0;
        std::vector<std::string> logs;
        void onUpdate(const VideoBatchUpdate& update) override {
            if (update.state == VideoBatchState::Retrying)
                ++retryingStates;
        }
        void onLog(std::uint64_t, const std::string& line) override { logs.push_back(line); }
    } observer;
    VideoBatchSettings settings;
    settings.detect = true;
    settings.accelerateFinal = false;
    settings.video = makeVideoSettings(shortVideoFixture().string());
    settings.deviceIndices = {0, 1};
    const auto jobs = prepareVideoBatch({shortVideoFixture().string()}, (tempDir / "no-retry").string(), true);
    VideoBatchControl control;
    const auto result = runVideoBatch(settings, jobs, control, &observer);
    EXPECT_EQ(result.succeeded, 0u);
    EXPECT_EQ(result.failed, 1u);
    ASSERT_EQ(result.results.size(), 1u);
    EXPECT_EQ(result.results[0].attempt, 1u);
    EXPECT_EQ(observer.retryingStates, 0);
    ASSERT_EQ(observer.logs.size(), 1u);
    EXPECT_EQ(observer.logs[0].find("will retry"), std::string::npos);
}
#endif

#if defined(_USE_EIGEN_)
TEST_F(WatermarkTest, EigenFusedExifMatchesHostRotateAllOrientations) {
    for (const auto& [w, h] : std::vector<std::pair<int, int>>{
             {43,  71 },
             {197, 213}
    }) {
        for (const int channels : {1, 3}) {
            const std::vector<uint8_t> displayed = jpegTestPattern(w, h, channels);
            for (int orient = 1; orient <= 8; ++orient) {
                const fs::path jpg = tempDir / std::format("exif_{}x{}_{}ch_o{}.jpg", w, h, channels, orient);
                writeOrientedJpeg(jpg, displayed, w, h, channels, orient);
                const ImageFileBuffer host = InternalUtils::loadImage(jpg.string(), true, true);
                const ImageFileBuffer fused = InternalUtils::loadImage(jpg.string(), false, true);
                ASSERT_EQ(fused.rows, host.rows) << orient;
                ASSERT_EQ(fused.cols, host.cols) << orient;
                ASSERT_EQ(fused.isRGB, host.isRGB) << orient;
                const auto& fg = fused.image.getGray();
                const auto& hg = host.image.getGray();
                ASSERT_EQ(fg.rows(), hg.rows());
                ASSERT_EQ(fg.cols(), hg.cols());
                EXPECT_EQ(std::memcmp(fg.data(), hg.data(), static_cast<size_t>(fg.size()) * sizeof(float)), 0) << w << "x" << h << " ch=" << channels << " orient=" << orient;
                if (channels == 3) {
                    for (int c = 0; c < 3; ++c) {
                        const auto& fr = fused.rgbImage.getRGB()[c];
                        const auto& hr = host.rgbImage.getRGB()[c];
                        EXPECT_EQ(std::memcmp(fr.data(), hr.data(), static_cast<size_t>(fr.size())), 0) << w << "x" << h << " ch=" << c << " orient=" << orient;
                    }
                }
            }
        }
    }
}
#endif
