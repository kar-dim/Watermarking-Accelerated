#include "buffer.hpp"
#include "CheckedSize.hpp"
#include "cimg_init.h"
#include "common_utils.hpp"
#include "ImageDecoders.hpp"
#include "ImageFileBuffer.hpp"
#include "ImagePixels.hpp"
#include "include/Utf8Path.hpp"
#include "OutputFile.hpp"
#include "TinyEXIF.h"
#include "utils.hpp"
#include <algorithm>
#include <cctype>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <webp/encode.h>
#include <zlib.h>

#if defined(_USE_OPENCL_)
#include "OclArray.hpp"
#include "OclQueueManager.hpp"
#include "opencl_utils.hpp"
#elif defined(_USE_CUDA_)
#include "cuda_utils.hpp"
#include "CudaArray.hpp"
#include "CudaCheck.hpp"
#include "CudaStreamManager.hpp"
#include "nvjpeg_utils.hpp"
#elif defined(_USE_EIGEN_)
#include "eigen_utils.hpp"
#endif

/*!
 *  \brief  Image I/O, format conversion, EXIF parsing, and buffer manipulation helper functions
 *  \author Dimitris Karatzas
 */

using std::string;
using namespace CommonUtils;

namespace {
string addSuffixBeforeExtension(const string& file, const string& suffix) {
    const std::u8string ext = WatermarkCore::pathFromUtf8(file).extension().u8string();
    checkError(ext.size() <= 1 || ext.size() > file.size() || file[file.size() - ext.size()] != '.', "Filename has no valid extension: " + file);
    const size_t dot = file.size() - ext.size();
    return file.substr(0, dot) + suffix + file.substr(dot);
}

string lowercaseExtension(const string& filePath) {
    const std::u8string ext = WatermarkCore::pathFromUtf8(filePath).extension().u8string();
    if (ext.size() <= 1)
        return {};
    string extension(reinterpret_cast<const char*>(ext.data() + 1), ext.size() - 1);
    std::transform(extension.begin(), extension.end(), extension.begin(), [](const unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return extension;
}

bool hasJpegExtension(const string& path) {
    const string extension = lowercaseExtension(path);
    return extension == "jpg" || extension == "jpeg";
}

// an image for the encoders
struct EncoderImage {
    int width = 0;
    int height = 0;
    // gray, RGB or RGBA
    int channels = 0;
    // interleaved samples of a row, valid until the next call
    std::function<const uint8_t*(int y)> row;
};

// 24-bit BMP export without CImg overhead
void saveBmp(const EncoderImage& image, const string& path) {
    constexpr size_t chunkBytes = size_t{1} << 20;
    const unsigned int width = image.width;
    const unsigned int height = image.height;
    const unsigned int align = (4 - (3 * width) % 4) % 4;
    const unsigned int rowBytes = (3 * width) + align;
    const unsigned int bufferSize = rowBytes * height;
    const unsigned int fileSize = 54 + bufferSize;
    const auto putLE32 = [](uint8_t* destination, const unsigned int value) {
        for (int byte = 0; byte < 4; byte++)
            destination[byte] = static_cast<uint8_t>(value >> (8 * byte));
    };
    uint8_t header[54] = {'B', 'M'};
    putLE32(header + 0x02, fileSize);
    header[0x0A] = 0x36;
    header[0x0E] = 0x28;
    putLE32(header + 0x12, width);
    putLE32(header + 0x16, height);
    header[0x1A] = 1;
    header[0x1C] = 24;
    putLE32(header + 0x22, bufferSize);
    header[0x27] = 0x1;
    header[0x2B] = 0x1;

    std::ofstream file(path, std::ofstream::binary);
    checkError(!file.write(reinterpret_cast<const char*>(header), sizeof(header)), "Unable to write the image file: " + path);
    // row padding bytes remain zero
    const size_t chunkRows = std::max<size_t>(chunkBytes / rowBytes, 1);
    std::vector<uint8_t> chunk(chunkRows * rowBytes, 0);
    size_t filledRows = 0;
    // bottom-up rows of BGR pixels
    for (int y = static_cast<int>(height) - 1; y >= 0; y--) {
        uint8_t* row = chunk.data() + (filledRows * rowBytes);
        const uint8_t* samples = image.row(y);
        for (unsigned int x = 0; x < width; x++)
            for (int channel = 0; channel < 3; channel++)
                row[(3 * x) + 2 - channel] = image.channels == 1 ? samples[x] : samples[(3 * x) + channel];
        if (++filledRows == chunkRows || y == 0) {
            checkError(!file.write(reinterpret_cast<const char*>(chunk.data()), static_cast<std::streamsize>(filledRows * rowBytes)), "Unable to write the image file: " + path);
            filledRows = 0;
        }
    }
    file.close();
    checkError(!file, "Unable to write the image file: " + path);
}

// libpng output to the file stream
void writePngBytes(png_structp png, png_bytep data, const png_size_t length) {
    auto* file = static_cast<std::ofstream*>(png_get_io_ptr(png));
    if (!file->write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(length)))
        png_error(png, "write failed");
}
void flushPng(png_structp) {}

// write 8-bit PNG, libpng errors longjmp, keep local objects trivially destructible
bool writePngRows(png_structp png, png_infop info, const EncoderImage& image) {
    if (setjmp(png_jmpbuf(png)))
        return false;
    const int colorType = image.channels == 1 ? PNG_COLOR_TYPE_GRAY : image.channels == 3 ? PNG_COLOR_TYPE_RGB : PNG_COLOR_TYPE_RGB_ALPHA;
    png_set_IHDR(png, info, image.width, image.height, 8, colorType, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    // up filter with run-length deflate for faster encoding
    png_set_filter(png, PNG_FILTER_TYPE_BASE, PNG_FILTER_UP);
    png_set_compression_strategy(png, Z_RLE);
    // also the size of the data chunks, each one costs two file writes
    png_set_compression_buffer_size(png, 1 << 18);
    png_write_info(png, info);
    for (int y = 0; y < image.height; y++)
        png_write_row(png, image.row(y));
    png_write_end(png, info);
    return true;
}

// PNG export with faster compression settings
void savePng(const EncoderImage& image, const string& path) {
    std::ofstream file(path, std::ofstream::binary);
    checkError(!file, "Unable to write the image file: " + path);
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png ? png_create_info_struct(png) : nullptr;
    if (!info) {
        png_destroy_write_struct(&png, nullptr);
        throw std::runtime_error("Unable to initialize the PNG encoder for: " + path);
    }
    png_set_write_fn(png, &file, writePngBytes, flushPng);
    const bool written = writePngRows(png, info, image);
    png_destroy_write_struct(&png, &info);
    checkError(!written, "Unable to write the image file: " + path);
    file.close();
    checkError(!file, "Unable to write the image file: " + path);
}

struct JpegWriter {
    jpeg_compress_struct info{};
    jpeg_error_mgr errors{};
    std::jmp_buf failure{};
    jpeg_destination_mgr destination{};
    std::ofstream& file;
    std::vector<uint8_t> output;

    explicit JpegWriter(std::ofstream& file) : file(file), output(size_t{1} << 18) {}
    JpegWriter(const JpegWriter&) = delete;
    JpegWriter& operator=(const JpegWriter&) = delete;
    ~JpegWriter() { jpeg_destroy_compress(&info); }
};

void failJpeg(j_common_ptr info) { std::longjmp(static_cast<JpegWriter*>(info->client_data)->failure, 1); }

void startJpegOutput(j_compress_ptr info) {
    auto& output = static_cast<JpegWriter*>(info->client_data)->output;
    info->dest->next_output_byte = output.data();
    info->dest->free_in_buffer = output.size();
}

void writeJpegOutput(j_compress_ptr info, const size_t bytes) {
    auto& writer = *static_cast<JpegWriter*>(info->client_data);
    if (!writer.file.write(reinterpret_cast<const char*>(writer.output.data()), static_cast<std::streamsize>(bytes)))
        failJpeg(reinterpret_cast<j_common_ptr>(info));
    startJpegOutput(info);
}

// libjpeg errors longjmp, keep local objects trivially destructible
bool writeJpegRows(JpegWriter& writer, const EncoderImage& image) {
    jpeg_compress_struct& info = writer.info;
    info.err = jpeg_std_error(&writer.errors);
    info.err->error_exit = failJpeg;
    info.client_data = &writer;
    if (setjmp(writer.failure))
        return false;
    jpeg_create_compress(&info);
    writer.destination.init_destination = startJpegOutput;
    // "free_in_buffer" is not updated for a full buffer
    writer.destination.empty_output_buffer = [](j_compress_ptr full) -> boolean {
        writeJpegOutput(full, static_cast<JpegWriter*>(full->client_data)->output.size());
        return TRUE;
    };
    writer.destination.term_destination = [](j_compress_ptr last) { writeJpegOutput(last, static_cast<JpegWriter*>(last->client_data)->output.size() - last->dest->free_in_buffer); };
    info.dest = &writer.destination;
    info.image_width = image.width;
    info.image_height = image.height;
    info.input_components = image.channels;
    info.in_color_space = image.channels == 1 ? JCS_GRAYSCALE : JCS_RGB;
    jpeg_set_defaults(&info);
    jpeg_set_quality(&info, 100, TRUE);
    jpeg_start_compress(&info, TRUE);
    while (info.next_scanline < info.image_height) {
        JSAMPROW row = const_cast<JSAMPROW>(image.row(static_cast<int>(info.next_scanline)));
        jpeg_write_scanlines(&info, &row, 1);
    }
    jpeg_finish_compress(&info);
    return true;
}

// JPEG export with the same settings as nvJPEG: quality 100 and 4:2:0 color
void saveJpeg(const EncoderImage& image, const string& path) {
    std::ofstream file(path, std::ofstream::binary);
    checkError(!file, "Unable to write the image file: " + path);
    JpegWriter writer(file);
    const bool written = writeJpegRows(writer, image);
    file.close();
    checkError(!written || !file, "Unable to write the image file: " + path);
}

void saveWebp(const EncoderImage& image, const string& path) {
    checkError(image.width > WEBP_MAX_DIMENSION || image.height > WEBP_MAX_DIMENSION, "Image dimensions exceed the WebP limit");
    const int channels = image.channels == 4 ? 4 : 3;
    const int stride = image.width * channels;
    std::vector<uint8_t> pixels(static_cast<size_t>(stride) * image.height);
    for (int y = 0; y < image.height; y++) {
        const uint8_t* samples = image.row(y);
        uint8_t* row = pixels.data() + (static_cast<size_t>(y) * stride);
        if (image.channels != 1)
            std::copy_n(samples, stride, row);
        else
            for (int x = 0; x < image.width; x++)
                std::fill_n(row + (3 * x), 3, samples[x]);
    }

    uint8_t* encoded = nullptr;
    const auto encode = channels == 4 ? WebPEncodeRGBA : WebPEncodeRGB;
    const size_t size = encode(pixels.data(), image.width, image.height, stride, 100.0f, &encoded);
    const std::unique_ptr<uint8_t, decltype(&WebPFree)> data(encoded, WebPFree);
    checkError(!data || !size, "WebP encoding failed");
    std::ofstream file(WatermarkCore::pathFromUtf8(path), std::ios::binary);
    file.write(reinterpret_cast<const char*>(data.get()), static_cast<std::streamsize>(size));
    file.close();
    checkError(!file, "Unable to write the WebP image file");
}

void saveTiff(const EncoderImage& image, const string& path) {
    Gray8BufferIO planes(image.width, image.height, 1, image.channels);
    for (int y = 0; y < image.height; y++) {
        const uint8_t* samples = image.row(y);
        for (int channel = 0; channel < image.channels; channel++) {
            uint8_t* plane = planes.data(0, y, 0, channel);
            for (int x = 0; x < image.width; x++)
                plane[x] = samples[(x * image.channels) + channel];
        }
    }
    planes.save_tiff(path.c_str(), 20);
}

// save image using encoder for file extension
void saveByExtension(const EncoderImage& image, const string& path) {
    const string extension = lowercaseExtension(path);
    if (extension == "png")
        savePng(image, path);
    else if (extension == "bmp")
        saveBmp(image, path);
    else if (hasJpegExtension(path))
        saveJpeg(image, path);
    else if (extension == "webp")
        saveWebp(image, path);
    else if (extension == "tif" || extension == "tiff")
        saveTiff(image, path);
    else
        throw std::runtime_error("Unsupported image format: " + extension);
}

// CImg keeps only the low byte of 16-bit samples and leaves the missing pixels of a short file unset
void checkPnmHeader(std::istream& input, const char type) {
    input.clear();
    input.seekg(2);
    // width, height and highest sample, bitmaps have no highest sample
    unsigned int values[3]{};
    for (unsigned int& value : std::span(values, type == '1' || type == '4' ? 2 : 3)) {
        for (int c = input.peek(); c == '#' || std::isspace(c); c = input.peek()) {
            if (c == '#')
                input.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
            else
                input.get();
        }
        checkError(!(input >> value), "Invalid PNM header");
    }
    checkError(values[2] > 255, "Unsupported image: 16 bits per sample, only 8-bit images are supported");
    InternalUtils::checkImageDimensions(values[1], values[0]);
    if (type != '5' && type != '6')
        return;
    const std::streamoff pixelOffset = static_cast<std::streamoff>(input.tellg()) + 1;
    const std::streamoff fileBytes = input.seekg(0, std::ios::end).tellg();
    checkError(fileBytes - pixelOffset < static_cast<std::streamoff>(values[0]) * values[1] * (type == '6' ? 3 : 1), "The PNM image is incomplete");
}

// unhandled orientations skip rotation
int exifOrientation(const TinyEXIF::EXIFInfo& exif) { return exif.Orientation >= 1 && exif.Orientation <= 8 ? exif.Orientation : 1; }

// decode image file to 8 bits per sample, the caller applies the orientation. Empty when the receiver took the image
Gray8BufferIO loadImage8(const string& imageFile, int& orientation, const ImageDecoders::StripReceiver* receiver = nullptr) {
    if (imageFile == "-")
        throw std::invalid_argument("Image input requires a file path");
    char header[12]{};
    std::ifstream input(imageFile, std::ios::binary);
    if (!input)
        throw std::runtime_error("Cannot open image: " + imageFile);
    input.read(header, sizeof(header));
    const auto matches = [&](const char* signature, size_t length) { return input.gcount() >= static_cast<std::streamsize>(length) && !std::memcmp(header, signature, length); };
    orientation = 1;
    Gray8BufferIO image;
    if (matches("\x89PNG\r\n\x1a\n", 8)) {
        image = ImageDecoders::loadPng(imageFile, orientation, receiver);
    } else if (matches("II*\0", 4) || matches("MM\0*", 4) || matches("II+\0", 4) || matches("MM\0+", 4))
        image = ImageDecoders::loadTiff(imageFile, orientation);
    else if (header[0] == 'P' && header[1] >= '1' && header[1] <= '6') {
        checkPnmHeader(input, header[1]);
        image.load_pnm(imageFile.c_str());
    } else if (matches("\xff\xd8\xff", 3)) {
        input.clear();
        input.seekg(0);
        orientation = exifOrientation(TinyEXIF::EXIFInfo(input));
        image = ImageDecoders::loadJpeg(imageFile, orientation, receiver);
    } else if (matches("BM", 2))
        image = ImageDecoders::loadBmp(imageFile);
    else if (input.gcount() == 12 && matches("RIFF", 4) && !std::memcmp(header + 8, "WEBP", 4)) {
        image.load_webp(imageFile.c_str());
        orientation = ImageDecoders::webpOrientation(input);
    } else
        throw std::runtime_error("Unsupported image format: " + imageFile);
    if (image.is_empty() && receiver)
        return image;
    checkError(image.depth() != 1, "Unsupported image depth");
    InternalUtils::checkImageDimensions(image.height(), image.width());
    InternalUtils::checkedElements(image.height(), image.width(), image.spectrum());
    return image;
}

// the EXIF orientation on the host (CImg), the same transforms as the upload kernels
void rotate(Gray8BufferIO& img, const int orientation) {
    switch (orientation) {
    case 2: img.mirror('x'); break;
    case 3: img.rotate(180); break;
    case 4: img.mirror('y'); break;
    case 5:
        img.mirror('x');
        img.rotate(270);
        break;
    case 6: img.rotate(90); break;
    case 7:
        img.mirror('x');
        img.rotate(90);
        break;
    case 8: img.rotate(270); break;
    default: break;
    }
}

} // namespace

// GPU helpers for CImg (row-major) -> GPU array (column-major) conversion
#if defined(_USE_GPU_)
namespace {
// orients planar 8-bit image on device to column-major RGB and float luma
std::pair<ImageOutputBuffer, ImageBuffer> orientOnDevice(const ImageOutputBuffer& source, const int orientation, const bool lumaOnly, std::vector<uint8_t>* preview) {
    const int channels = source.getChannels();
    const bool keepRgb = channels == 3 && !lumaOnly;
    const int srcRows = source.getRows();
    const int srcCols = source.getCols();
    const bool swapAxes = orientation >= 5;
    const int rows = swapAxes ? srcCols : srcRows;
    const int cols = swapAxes ? srcRows : srcCols;
#if defined(_USE_CUDA_)
    const cudaStream_t stream = CudaStreamManager::getInstance().getComputeStream();
    CudaArray<uint8_t> rgb = keepRgb ? CudaArray<uint8_t>(rows, cols, 3, stream) : CudaArray<uint8_t>();
    CudaArray<float> gray(rows, cols, stream);
    CudaArray<uint8_t> display = preview ? CudaArray<uint8_t>(rows, cols, channels, stream) : CudaArray<uint8_t>();
    cuda_utils::launchOrientRowMajorToColMajorKernel(source.data(), rgb.data(), gray.data(), display.data(), srcCols, srcRows, channels, orientation, stream);
#elif defined(_USE_OPENCL_)
    auto& mgr = OclQueueManager::getInstance();
    const cl_command_queue queue = mgr.getQueueRaw();
    OclArray<uint8_t> rgb = keepRgb ? OclArray<uint8_t>(rows, cols, 3, queue) : OclArray<uint8_t>();
    OclArray<float> gray(rows, cols, queue);
    OclArray<uint8_t> display = preview ? OclArray<uint8_t>(rows, cols, channels, queue) : OclArray<uint8_t>();
    cl_utils::launchOrientRowMajorToColMajor(source.clBuffer(), rgb.clBuffer(), gray.clBuffer(), display.clBuffer(), srcCols, srcRows, channels, orientation, mgr.getQueue());
#endif
    if (preview) {
        preview->resize(display.bytes());
        display.toHost(preview->data());
    }
    return {std::move(rgb), std::move(gray)};
}

// upload image and orient on device
std::pair<ImageOutputBuffer, ImageBuffer> uploadOriented(const Gray8BufferIO& img, const int orientation, const bool lumaOnly, std::vector<uint8_t>* preview) {
#if defined(_USE_CUDA_)
    const ImageOutputBuffer source(img.height(), img.width(), img.spectrum(), img.data(), CudaStreamManager::getInstance().getComputeStream());
    return orientOnDevice(source, orientation, lumaOnly, preview);
#elif defined(_USE_OPENCL_)
    const cl_command_queue queue = OclQueueManager::getInstance().getQueueRaw();
    struct UnwindSync {
        cl_command_queue queue;
        bool armed = true;
        ~UnwindSync() {
            if (armed)
                clFinish(queue);
        }
    } sync{queue};
    const ImageOutputBuffer source = ImageOutputBuffer::fromHostAsync(img.height(), img.width(), img.spectrum(), img.data(), queue);
    auto result = orientOnDevice(source, orientation, lumaOnly, preview);
    if (!preview)
        OclQueueManager::getInstance().getQueue().finish();
    sync.armed = false;
    return result;
#endif
}
} // namespace
#endif

#if defined(_USE_CUDA_)
namespace {
// file buffer when header matches JPEG SOI marker
std::vector<uint8_t> readJpegFile(const string& imageFile) {
    std::ifstream fileStream(imageFile, std::ifstream::binary | std::ifstream::ate);
    const std::streamoff size = fileStream ? static_cast<std::streamoff>(fileStream.tellg()) : 0;
    // the CPU decoder reads larger files in small blocks
    constexpr std::streamoff maxBytes = std::numeric_limits<int>::max();
    std::vector<uint8_t> file(size >= 2 && size <= maxBytes ? 2 : 0);
    if (file.empty() || !fileStream.seekg(0).read(reinterpret_cast<char*>(file.data()), 2) || file[0] != 0xFF || file[1] != 0xD8)
        return {};
    file.resize(static_cast<size_t>(size));
    fileStream.read(reinterpret_cast<char*>(file.data() + 2), size - 2);
    return fileStream ? file : std::vector<uint8_t>();
}
} // namespace
#endif

namespace {
void checkAlphaFormat(const string& path, const bool hasAlpha) {
    const string extension = lowercaseExtension(path);
    if (hasAlpha && (extension == "bmp" || extension == "jpg" || extension == "jpeg"))
        throw std::runtime_error((extension == "bmp" ? "BMP" : "JPEG") + string(" format does not support an alpha channel, save as PNG, TIFF or WebP instead: ") + path);
}
} // namespace

void InternalUtils::saveImageAtomic(const string& imagePath, const string& suffix, const ImageOutputBuffer& watermark, const std::vector<uint8_t>& alphaChannel) {
    const string finalPath = addSuffixBeforeExtension(imagePath, suffix);
    // check here to show the requested filename in errors
    checkAlphaFormat(finalPath, !alphaChannel.empty());
    OutputFile output;
    output.prepare(finalPath, true);
    InternalUtils::saveImage(output.path(), "", watermark, alphaChannel);
    output.commit();
}

void InternalUtils::saveImage(
    const string& imagePath, const string& suffix, const ImageOutputBuffer& watermark, const std::vector<uint8_t>& alphaChannel, [[maybe_unused]] const std::function<void()>& deviceDone) {
    const string watermarkedFile = addSuffixBeforeExtension(imagePath, suffix);
    checkAlphaFormat(watermarkedFile, !alphaChannel.empty());
#if defined(_USE_GPU_)
    const int rows = watermark.getRows();
    const int cols = watermark.getCols();
    const int channels = watermark.getChannels();
    const bool hasAlpha = !alphaChannel.empty();
#if defined(_USE_CUDA_)
    // async save may run on another thread, activate device first
    const cuda_utils::ScopedDevice binding(watermark.getDeviceIndex());
    CUDA_CHECK(binding.status);
    auto stream = CudaStreamManager::getInstance().getComputeStream();
    CudaArray<uint8_t> rowMajor(rows, cols, channels, stream);
    cuda_utils::launchColMajorToRowMajorU8Kernel(watermark.data(), rowMajor.data(), cols, rows, channels, stream);
    // encode JPEG on device, download bitstream and fall back to CImg on failure
    if (!hasAlpha && hasJpegExtension(watermarkedFile)) {
        if (const std::vector<uint8_t> jpeg = nvjpeg_utils::encode(rowMajor, stream); !jpeg.empty()) {
            rowMajor = {};
            if (deviceDone)
                deviceDone();
            std::ofstream file(watermarkedFile, std::ofstream::binary);
            file.write(reinterpret_cast<const char*>(jpeg.data()), static_cast<std::streamsize>(jpeg.size()));
            file.close();
            checkError(!file, "Unable to write the image file: " + watermarkedFile);
            return;
        }
    }
#elif defined(_USE_OPENCL_)
    const OclQueueManager::Binding binding(watermark.getOwner());
    auto& mgr = OclQueueManager::getInstance();
    OclArray<uint8_t> rowMajor(rows, cols, channels, mgr.getQueueRaw());
    cl_utils::launchColMajorToRowMajorU8(watermark.clBuffer(), rowMajor.clBuffer(), cols, rows, channels, mgr.getQueue());
#endif
    const size_t planeSize = static_cast<size_t>(cols) * rows;
    const auto pixels = std::make_unique_for_overwrite<uint8_t[]>(planeSize * channels);
    rowMajor.toHost(pixels.get());
    rowMajor = {};
    if (deviceDone)
        deviceDone();
    checkError(hasAlpha && alphaChannel.size() != planeSize, "Invalid alpha plane size");
    EncoderImage image{cols, rows, hasAlpha ? 4 : channels, {}};
    std::vector<uint8_t> interleaved(static_cast<size_t>(cols) * image.channels);
    image.row = [&](const int y) -> const uint8_t* {
        const size_t offset = static_cast<size_t>(y) * cols;
        const uint8_t* const red = pixels.get() + offset;
        if (channels == 1)
            return red;
        ImagePixels::interleaveRow(red, red + planeSize, red + (2 * planeSize), hasAlpha ? alphaChannel.data() + offset : nullptr, interleaved.data(), cols, image.channels);
        return interleaved.data();
    };
    saveByExtension(image, watermarkedFile);
#elif defined(_USE_EIGEN_)
    const bool isRGB = watermark.isRGB(), hasAlpha = !alphaChannel.empty();
    const Gray8Buffer& firstPlane = isRGB ? watermark.getRGB()[0] : watermark.getGray();
    const int rows = static_cast<int>(firstPlane.rows()), cols = static_cast<int>(firstPlane.cols());
    const int channels = isRGB ? 3 : 1;
    checkError(hasAlpha && (!isRGB || alphaChannel.size() != static_cast<size_t>(cols) * rows), "Invalid alpha plane size");
    EncoderImage image{cols, rows, hasAlpha ? 4 : channels, {}};
    // the encoders read rows, a strip reads each column of the planes once per cache line
    constexpr int stripRows = 64;
    const size_t stripBytes = static_cast<size_t>(cols) * stripRows;
    std::vector<uint8_t> strip(stripBytes * channels), interleaved(static_cast<size_t>(cols) * image.channels);
    int loadedStrip = -1;
    image.row = [&](const int y) -> const uint8_t* {
        if (loadedStrip != y / stripRows) {
            loadedStrip = y / stripRows;
            const int firstRow = loadedStrip * stripRows;
            for (int channel = 0; channel < channels; channel++)
                eigen_utils::eigenToRows(isRGB ? watermark.getRGB()[channel] : firstPlane, firstRow, std::min(stripRows, rows - firstRow), strip.data() + (channel * stripBytes));
        }
        const uint8_t* const red = strip.data() + (static_cast<size_t>(y % stripRows) * cols);
        if (!isRGB)
            return red;
        ImagePixels::interleaveRow(red, red + stripBytes, red + (2 * stripBytes), hasAlpha ? alphaChannel.data() + (static_cast<size_t>(y) * cols) : nullptr, interleaved.data(), cols, image.channels);
        return interleaved.data();
    };
    saveByExtension(image, watermarkedFile);
#endif
}

ImageFileBuffer InternalUtils::loadImage(const string& imageFile, const bool captureOriginal, [[maybe_unused]] const bool parallel, const bool lumaOnly, ImageFileBuffer reuse) {
    ImageFileBuffer buf;
#if defined(_USE_EIGEN_)
    buf.rgbImage = std::move(reuse.rgbImage);
    buf.image = std::move(reuse.image);
    buf.alphaChannel = std::move(reuse.alphaChannel);
    buf.alphaChannel.clear();
#endif
    auto& rgbImage = buf.rgbImage;
    auto& image = buf.image;
    auto& alphaChannel = buf.alphaChannel;
    auto& rows = buf.rows;
    auto& cols = buf.cols;
    auto& isRGB = buf.isRGB;
#if defined(_USE_CUDA_)
    // read JPEG once, nvJPEG decodes on device, fall back to libjpeg on error
    const std::vector<uint8_t> jpeg = readJpegFile(imageFile);
    // nvJPEG converts every color JPEG from YCbCr
    if (!jpeg.empty() && !ImageDecoders::jpegStoresRgb(jpeg.data(), jpeg.size())) {
        const cudaStream_t stream = CudaStreamManager::getInstance().getComputeStream();
        if (auto decoded = nvjpeg_utils::decode(jpeg.data(), jpeg.size(), stream)) {
            const int orientation = exifOrientation(TinyEXIF::EXIFInfo(jpeg.data(), static_cast<unsigned>(jpeg.size())));
            const bool swapAxes = orientation >= 5;
            rows = swapAxes ? decoded->getCols() : decoded->getRows();
            cols = swapAxes ? decoded->getRows() : decoded->getCols();
            if (captureOriginal)
                buf.previewChannels = decoded->getChannels();
            auto [rgb, gray] = orientOnDevice(*decoded, orientation, lumaOnly, captureOriginal ? &buf.originalPreview : nullptr);
            isRGB = !rgb.empty();
            rgbImage = std::move(rgb);
            image = std::move(gray);
            if (!captureOriginal)
                CUDA_CHECK(cudaStreamSynchronize(stream));
            return buf;
        }
    }
#endif
    int orientation = 1;
#if defined(_USE_EIGEN_)
    const auto rgbPlanes = [&]() -> EigenArrayU8RGB* {
        if (lumaOnly)
            return nullptr;
        if (!rgbImage.isRGB())
            rgbImage = ImageOutputBuffer(EigenArrayU8RGB());
        return &rgbImage.getRGB();
    };
    // one thread converts each strip while it is still in its cache, several threads need the whole image
    int stripOrientation = 1;
    const ImageDecoders::StripReceiver receiver{[&](const int width, const int height, const int stripChannels, const int storedOrientation) {
                                                    stripOrientation = storedOrientation;
                                                    rows = storedOrientation >= 5 ? width : height;
                                                    cols = storedOrientation >= 5 ? height : width;
                                                    return stripChannels == 3;
                                                },
        [&](const Gray8BufferIO& strip, const int firstRow, const int stripRows) {
            eigen_utils::rgbStripToEigen(strip, firstRow, stripRows, stripOrientation >= 5 ? cols : rows, rgbPlanes(), image.getGray(), stripOrientation, false);
        }};
    auto cimgRgb = loadImage8(imageFile, orientation, parallel || captureOriginal ? nullptr : &receiver);
    if (cimgRgb.is_empty()) {
        isRGB = !lumaOnly;
        if (lumaOnly)
            rgbImage = {};
        return buf;
    }
#else
    auto cimgRgb = loadImage8(imageFile, orientation);
#endif
    const int channels = cimgRgb.spectrum();
#if defined(_USE_GPU_)
    // upload kernel orients image and generates preview
    const bool hostImage = channels == 4;
    const int deviceOrientation = hostImage ? 1 : orientation;
    if (hostImage)
        rotate(cimgRgb, orientation);
    const bool swapAxes = deviceOrientation >= 5;
    rows = swapAxes ? cimgRgb.width() : cimgRgb.height();
    cols = swapAxes ? cimgRgb.height() : cimgRgb.width();
#else
    const bool hostImage = captureOriginal || channels == 4;
    const int eigenOrientation = hostImage ? 1 : orientation;
    if (hostImage)
        rotate(cimgRgb, orientation);
    const bool swapAxes = eigenOrientation >= 5 && eigenOrientation <= 8;
    rows = swapAxes ? cimgRgb.width() : cimgRgb.height();
    cols = swapAxes ? cimgRgb.height() : cimgRgb.width();
#endif

    if (captureOriginal && (channels == 1 || channels == 3 || channels == 4)) {
        buf.previewChannels = channels;
        // convert CPU pixels for single image preview
        if (hostImage) {
            const size_t planeSize = static_cast<size_t>(rows) * cols;
            buf.originalPreview.resize(planeSize * channels);
            ImagePixels::makePreview(cimgRgb.data(), buf.originalPreview.data(), planeSize, channels);
        }
    }

#if defined(_USE_GPU_)
#if defined(_USE_CUDA_)
    auto stream = CudaStreamManager::getInstance().getComputeStream();
#endif
    std::vector<uint8_t>* devicePreview = captureOriginal && !hostImage ? &buf.originalPreview : nullptr;
    switch (channels) {
    case 1: image = uploadOriented(cimgRgb, deviceOrientation, lumaOnly, devicePreview).second; break;
    case 3: {
        auto [rgb, gray] = uploadOriented(cimgRgb, deviceOrientation, lumaOnly, devicePreview);
        isRGB = !rgb.empty();
        rgbImage = std::move(rgb);
        image = std::move(gray);
        break;
    }
    case 4: {
        const uint8_t* alphaPlane = cimgRgb.data(0, 0, 0, 3);
        alphaChannel.assign(alphaPlane, alphaPlane + static_cast<size_t>(cimgRgb.width()) * cimgRgb.height());
        auto rgbView = cimgRgb.get_shared_channels(0, 2);
        ImagePixels::clearTransparent(rgbView.data(), alphaChannel.data(), alphaChannel.size());
        auto [rgb, gray] = uploadOriented(rgbView, deviceOrientation, lumaOnly, nullptr);
        isRGB = !rgb.empty();
        rgbImage = std::move(rgb);
        image = std::move(gray);
        break;
    }
    case 2: throw std::runtime_error("Unsupported 2-channel grayscale+alpha image format: " + imageFile);
    default: throw std::runtime_error("Invalid image dimensions");
    }
#if defined(_USE_CUDA_)
    if (!devicePreview)
        CUDA_CHECK(cudaStreamSynchronize(stream));
#endif
#elif defined(_USE_EIGEN_)
    switch (channels) {
    case 1:
        rgbImage = {};
        image = eigen_utils::cimgToEigenGray(cimgRgb, parallel, eigenOrientation);
        break;
    case 3: eigen_utils::rgbStripToEigen(cimgRgb, 0, cimgRgb.height(), cimgRgb.height(), rgbPlanes(), image.getGray(), eigenOrientation, parallel); break;
    case 4: {
        const uint8_t* alphaPlane = cimgRgb.data(0, 0, 0, 3);
        alphaChannel.assign(alphaPlane, alphaPlane + static_cast<size_t>(cimgRgb.width()) * cimgRgb.height());
        auto rgbView = cimgRgb.get_shared_channels(0, 2);
        if (parallel)
            ImagePixels::clearTransparent(rgbView.data(), alphaChannel.data(), alphaChannel.size());
        else
            ImagePixels::clearTransparentSerial(rgbView.data(), alphaChannel.data(), alphaChannel.size());
        eigen_utils::rgbStripToEigen(rgbView, 0, rgbView.height(), rgbView.height(), rgbPlanes(), image.getGray(), 1, parallel);
        break;
    }
    case 2: throw std::runtime_error("Unsupported 2-channel grayscale+alpha image format: " + imageFile);
    default: throw std::runtime_error("Invalid image dimensions");
    }
    if (lumaOnly)
        rgbImage = {};
    isRGB = rgbImage.isRGB();
#endif
    return buf;
}

int InternalUtils::batchLoadThreads() { return std::clamp(static_cast<int>(std::thread::hardware_concurrency()) / 4, 2, 8); }

ImageBuffer InternalUtils::castToFloatGray(const ImageOutputBuffer& buffer, const bool isRGB) {
#if defined(_USE_CUDA_)
    const int planeSize = buffer.getRows() * buffer.getCols();
    const int channels = isRGB ? 3 : 1;
    auto stream = CudaStreamManager::getInstance().getComputeStream();
    CudaArray<float> gray(buffer.getRows(), buffer.getCols(), stream);
    cuda_utils::launchU8ToFloatGrayKernel(buffer.data(), gray.data(), planeSize, channels, stream);
    return gray;
#elif defined(_USE_OPENCL_)
    const int planeSize = buffer.getRows() * buffer.getCols();
    const int channels = isRGB ? 3 : 1;
    auto& mgr = OclQueueManager::getInstance();
    OclArray<float> gray(buffer.getRows(), buffer.getCols(), mgr.getQueueRaw());
    cl_utils::launchU8ToFloatGray(buffer.clBuffer(), gray.clBuffer(), planeSize, channels, mgr.getQueue());
    return gray;
#else
    return isRGB ? eigen_utils::u8RgbToFloatGray(buffer.getRGB()) : eigen_utils::u8GrayToFloat(buffer.getGray());
#endif
}
