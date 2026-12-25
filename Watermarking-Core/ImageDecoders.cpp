#include "CheckedSize.hpp"
#include "cimg_init.h"
#include "common_utils.hpp"
#include "ImageDecoders.hpp"
#include "TinyEXIF.h"
#include <algorithm>
#include <array>
#include <bit>
#include <csetjmp>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <istream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <jpeglib.h>
#include <png.h>
#include <tiffio.h>
#include <zlib.h>

/*!
 *  \brief  PNG, JPEG, BMP, TIFF and EXIF orientation readers
 *  \author Dimitris Karatzas
 */

using CommonUtils::checkError;
using std::string;

namespace {
uint16_t le16(const uint8_t* bytes) { return static_cast<uint16_t>(bytes[0] | (bytes[1] << 8)); }
uint32_t le32(const uint8_t* bytes) { return le16(bytes) | (static_cast<uint32_t>(le16(bytes + 2)) << 16); }
uint32_t be32(const uint8_t* bytes) { return (static_cast<uint32_t>(bytes[0]) << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3]; }

bool readBytes(std::istream& file, uint8_t* destination, const size_t size) { return static_cast<bool>(file.read(reinterpret_cast<char*>(destination), static_cast<std::streamsize>(size))); }

void checkSampleBits(const int bits) { checkError(bits > 8, "Unsupported image: " + std::to_string(bits) + " bits per sample, only 8-bit images are supported"); }

// 16 RGB pixels at a time, MSVC does not vectorize the scalar loop
size_t splitRgbBlocks(const uint8_t* row, uint8_t* output, const size_t planeBytes, const size_t width) {
    const __m128i planeOrder = _mm_setr_epi8(0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11, -1, -1, -1, -1);
    size_t x = 0;
    // the last load reads 4 bytes after its 4 pixels
    for (; x + 18 <= width; x += 16) {
        const auto fourPixels = [&](const size_t first) { return _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + (3 * (x + first)))), planeOrder); };
        const __m128i pixels0 = fourPixels(0), pixels4 = fourPixels(4), pixels8 = fourPixels(8), pixels12 = fourPixels(12);
        const __m128i redGreenLow = _mm_unpacklo_epi32(pixels0, pixels4), redGreenHigh = _mm_unpacklo_epi32(pixels8, pixels12);
        const __m128i blue = _mm_unpacklo_epi64(_mm_unpackhi_epi32(pixels0, pixels4), _mm_unpackhi_epi32(pixels8, pixels12));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(output + x), _mm_unpacklo_epi64(redGreenLow, redGreenHigh));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(output + planeBytes + x), _mm_unpackhi_epi64(redGreenLow, redGreenHigh));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(output + (2 * planeBytes) + x), blue);
    }
    return x;
}

template <size_t Channels>
void splitSamples(const uint8_t* row, uint8_t* output, const size_t planeBytes, const size_t width) {
    size_t x = 0;
    if constexpr (Channels == 3)
        x = splitRgbBlocks(row, output, planeBytes, width);
    for (; x < width; ++x)
        for (size_t channel = 0; channel < Channels; ++channel)
            output[(channel * planeBytes) + x] = row[(x * Channels) + channel];
}

// interleaved samples of row "y" into the planes of the image
void splitRow(const uint8_t* row, const uint32_t y, Gray8BufferIO& image) {
    const size_t width = image.width();
    const size_t planeBytes = width * image.height();
    uint8_t* const output = image.data(0, y);
    switch (image.spectrum()) {
    case 1: std::copy_n(row, width, output); break;
    case 2: splitSamples<2>(row, output, planeBytes, width); break;
    case 3: splitSamples<3>(row, output, planeBytes, width); break;
    default: splitSamples<4>(row, output, planeBytes, width); break;
    }
}

// decoded rows go to a whole image or in strips to the receiver
class RowOutput {
  public:
    RowOutput(Gray8BufferIO& image, const ImageDecoders::StripReceiver* receiver) : image(image), receiver(receiver) {}

    void start(const uint32_t width, const uint32_t height, const int channels, const int orientation) {
        constexpr uint32_t stripRows = 64;
        imageRows = height;
        inStrips = receiver && receiver->start(static_cast<int>(width), static_cast<int>(height), channels, orientation);
        image.assign(width, inStrips ? std::min(stripRows, height) : height, 1, channels);
    }

    void write(const uint8_t* samples, const uint32_t y) {
        const uint32_t stripRow = inStrips ? y % image.height() : y;
        splitRow(samples, stripRow, image);
        if (inStrips && (stripRow + 1 == static_cast<uint32_t>(image.height()) || y + 1 == imageRows))
            receiver->next(image, static_cast<int>(y - stripRow), static_cast<int>(stripRow) + 1);
    }

    bool strips() const { return inStrips; }

  private:
    Gray8BufferIO& image;
    const ImageDecoders::StripReceiver* receiver;
    uint32_t imageRows = 0;
    bool inStrips = false;
};

void readPngBytes(png_structp png, png_bytep destination, const png_size_t size) {
    if (!readBytes(*static_cast<std::istream*>(png_get_io_ptr(png)), destination, size))
        png_error(png, "the file is incomplete");
}

void failPng(png_structp png, png_const_charp message) {
    *static_cast<string*>(png_get_error_ptr(png)) = message;
    png_longjmp(png, 1);
}
void ignorePngWarning(png_structp, png_const_charp) {}

struct PngReader {
    string message;
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, &message, failPng, ignorePngWarning);
    png_infop info = png ? png_create_info_struct(png) : nullptr;
    std::vector<uint8_t> rows;

    PngReader() = default;
    PngReader(const PngReader&) = delete;
    PngReader& operator=(const PngReader&) = delete;
    ~PngReader() { png_destroy_read_struct(&png, &info, nullptr); }
};

// libpng errors longjmp, keep local objects trivially destructible
bool readPng(PngReader& reader, Gray8BufferIO& image) {
    png_structp png = reader.png;
    png_infop info = reader.info;
    if (setjmp(png_jmpbuf(png)))
        return false;
    png_read_info(png, info);
    const png_uint_32 width = png_get_image_width(png, info), height = png_get_image_height(png, info);
    checkSampleBits(png_get_bit_depth(png, info));
    InternalUtils::checkImageDimensions(height, width);
    // palette to RGB, 1-4 bit gray to 8-bit, transparent color to alpha
    png_set_expand(png);
    const int passes = png_set_interlace_handling(png);
    png_read_update_info(png, info);
    const size_t rowBytes = png_get_rowbytes(png, info);
    // every pass of an interlaced image updates the rows of the previous pass
    const bool interlaced = passes > 1;
    reader.rows.resize(interlaced ? rowBytes * height : rowBytes);
    image.assign(width, height, 1, png_get_channels(png, info));
    for (int pass = 1; pass <= passes; ++pass)
        for (png_uint_32 y = 0; y < height; ++y) {
            uint8_t* const row = reader.rows.data() + (interlaced ? y * rowBytes : 0);
            png_read_row(png, row, nullptr);
            if (pass == passes)
                splitRow(row, y, image);
        }
    png_read_end(png, nullptr);
    return true;
}

struct JpegReader {
    jpeg_decompress_struct info{};
    jpeg_error_mgr errors{};
    jpeg_progress_mgr progress{};
    std::jmp_buf failure{};
    char message[JMSG_LENGTH_MAX]{};
    std::vector<uint8_t> row;
    // BUG fix: the libjpeg DLL has another C runtime in Debug builds and cannot read a FILE of this program
    jpeg_source_mgr source{};
    std::FILE* file;
    std::vector<uint8_t> input;

    explicit JpegReader(std::FILE* file) : file(file), input(size_t{1} << 18) {}
    JpegReader(const JpegReader&) = delete;
    JpegReader& operator=(const JpegReader&) = delete;
    ~JpegReader() { jpeg_destroy_decompress(&info); }
};

void failJpeg(j_common_ptr info) {
    auto& reader = *static_cast<JpegReader*>(info->client_data);
    info->err->format_message(info, reader.message);
    std::longjmp(reader.failure, 1);
}
void ignoreJpegWarning(j_common_ptr) {}

boolean fillJpegInput(j_decompress_ptr info) {
    auto& reader = *static_cast<JpegReader*>(info->client_data);
    size_t bytes = std::fread(reader.input.data(), 1, reader.input.size(), reader.file);
    if (bytes == 0) {
        // the rows of a truncated file end here, an end marker lets libjpeg finish the image
        reader.input[bytes++] = 0xFF;
        reader.input[bytes++] = JPEG_EOI;
    }
    info->src->next_input_byte = reader.input.data();
    info->src->bytes_in_buffer = bytes;
    return TRUE;
}

void skipJpegInput(j_decompress_ptr info, const long count) {
    size_t bytes = count > 0 ? static_cast<size_t>(count) : 0;
    while (bytes > info->src->bytes_in_buffer) {
        bytes -= info->src->bytes_in_buffer;
        fillJpegInput(info);
    }
    info->src->next_input_byte += bytes;
    info->src->bytes_in_buffer -= bytes;
}

// a few bytes per scan can keep the decoder busy for minutes
void limitJpegScans(j_common_ptr info) {
    constexpr int maxScans = 100;
    auto& reader = *static_cast<JpegReader*>(info->client_data);
    if (reader.info.input_scan_number <= maxScans)
        return;
    std::snprintf(reader.message, sizeof(reader.message), "more than %d scans", maxScans);
    std::longjmp(reader.failure, 1);
}

// libjpeg errors longjmp, keep local objects trivially destructible
bool readJpeg(JpegReader& reader, const int orientation, RowOutput& output) {
    jpeg_decompress_struct& info = reader.info;
    info.err = jpeg_std_error(&reader.errors);
    info.err->error_exit = failJpeg;
    info.err->output_message = ignoreJpegWarning;
    info.client_data = &reader;
    if (setjmp(reader.failure))
        return false;
    jpeg_create_decompress(&info);
    reader.progress.progress_monitor = limitJpegScans;
    info.progress = &reader.progress;
    reader.source.init_source = [](j_decompress_ptr) {};
    reader.source.fill_input_buffer = fillJpegInput;
    reader.source.skip_input_data = skipJpegInput;
    reader.source.resync_to_restart = jpeg_resync_to_restart;
    reader.source.term_source = [](j_decompress_ptr) {};
    info.src = &reader.source;
    jpeg_read_header(&info, TRUE);
    checkError(info.num_components == 4, "Unsupported image: CMYK JPEG, only grayscale and RGB JPEG images are supported");
    checkError(info.num_components != 1 && info.num_components != 3, "Unsupported image: JPEG with " + std::to_string(info.num_components) + " components");
    // libjpeg allocates whole progressive images when it starts
    InternalUtils::checkImageDimensions(info.image_height, info.image_width);
    jpeg_start_decompress(&info);
    output.start(info.output_width, info.output_height, info.output_components, orientation);
    // libjpeg-turbo writes aligned rows OVER the cache, let's start one byte later to keep them cached (for splitRow)
    reader.row.resize((static_cast<size_t>(info.output_width) * info.output_components) + 1);
    while (info.output_scanline < info.output_height) {
        const JDIMENSION y = info.output_scanline;
        JSAMPROW row = reader.row.data() + 1;
        jpeg_read_scanlines(&info, &row, 1);
        output.write(row, y);
    }
    jpeg_finish_decompress(&info);
    return true;
}

// "index" of a row of packed 1, 2, 4 or 8-bit samples
int packedSample(const uint8_t* row, const size_t index, const int bits) {
    const size_t position = index * bits;
    return (row[position >> 3] >> (8 - bits - static_cast<int>(position & 7))) & ((1 << bits) - 1);
}

struct BitField {
    uint32_t mask = 0;
    int shift = 0;
    uint32_t highest = 0;

    explicit BitField(const uint32_t mask = 0) : mask(mask), shift(mask ? std::countr_zero(mask) : 0), highest(mask >> shift) {}
    uint8_t value(const uint32_t pixel) const { return highest ? static_cast<uint8_t>(((static_cast<uint64_t>((pixel & mask) >> shift) * 255) + (highest / 2)) / highest) : uint8_t{0}; }
};

// orientation of a TIFF structure, with or without the "Exif" marker of JPEG files
int exifOrientation(std::vector<uint8_t> segment) {
    constexpr uint8_t marker[6] = {'E', 'x', 'i', 'f', 0, 0};
    if (segment.size() < sizeof(marker) || std::memcmp(segment.data(), marker, sizeof(marker)) != 0)
        segment.insert(segment.begin(), std::begin(marker), std::end(marker));
    TinyEXIF::EXIFInfo exif;
    exif.parseFromEXIFSegment(segment.data(), static_cast<unsigned>(segment.size()));
    return exif.Orientation >= 1 && exif.Orientation <= 8 ? exif.Orientation : 1;
}

// real EXIF data is far smaller
constexpr uint32_t maxExifBytes = 1u << 24;

template <typename ReadHeader>
int chunkOrientation(std::istream& file, const char* wanted, const uint32_t trailer, const ReadHeader& readHeader) {
    char name[4]{};
    while (const std::optional<uint32_t> size = readHeader(name)) {
        if (std::memcmp(name, wanted, 4) == 0) {
            std::vector<uint8_t> segment(std::min(*size, maxExifBytes));
            return *size <= maxExifBytes && readBytes(file, segment.data(), segment.size()) ? exifOrientation(std::move(segment)) : 1;
        }
        file.seekg(static_cast<std::streamoff>(*size) + trailer, std::ios::cur);
    }
    return 1;
}

// PNG row filters for 3 or 4 byte pixels, rows need spare bytes because every load and store takes 4 or 32 bytes
template <int Channels>
struct PngFilters {
    static constexpr size_t spareBytes = 32;

    static __m128i load(const uint8_t* bytes) { return _mm_loadu_si32(bytes); }
    static __m128i loadWide(const uint8_t* bytes) { return _mm_cvtepu8_epi16(load(bytes)); }
    static void store(uint8_t* bytes, const __m128i pixel) { _mm_storeu_si32(bytes, pixel); }
    static void storeWide(uint8_t* bytes, const __m128i pixel) { store(bytes, _mm_packus_epi16(pixel, pixel)); }

    static void subtract(const uint8_t* in, uint8_t* out, const size_t width) {
        __m128i left = _mm_setzero_si128();
        for (size_t x = 0; x < width * Channels; x += Channels) {
            left = _mm_add_epi8(left, load(in + x));
            store(out + x, left);
        }
    }

    static void up(const uint8_t* in, const uint8_t* above, uint8_t* out, const size_t width) {
        for (size_t x = 0; x < width * Channels; x += 32)
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(out + x), _mm256_add_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + x)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(above + x))));
    }

    static void average(const uint8_t* in, const uint8_t* above, uint8_t* out, const size_t width) {
        __m128i left = _mm_setzero_si128();
        for (size_t x = 0; x < width * Channels; x += Channels) {
            const __m128i top = load(above + x);
            // _mm_avg_epu8 rounds up, PNG rounds down
            const __m128i mean = _mm_sub_epi8(_mm_avg_epu8(left, top), _mm_and_si128(_mm_xor_si128(left, top), _mm_set1_epi8(1)));
            left = _mm_add_epi8(mean, load(in + x));
            store(out + x, left);
        }
    }

    static __m128i paethPixel(const __m128i left, const __m128i above, const __m128i aboveLeft, const __m128i filtered) {
        const __m128i leftChange = _mm_sub_epi16(above, aboveLeft), aboveChange = _mm_sub_epi16(left, aboveLeft);
        const __m128i leftError = _mm_abs_epi16(leftChange), aboveError = _mm_abs_epi16(aboveChange), cornerError = _mm_abs_epi16(_mm_add_epi16(leftChange, aboveChange));
        const __m128i smallest = _mm_min_epi16(cornerError, _mm_min_epi16(leftError, aboveError));
        const __m128i aboveOrCorner = _mm_blendv_epi8(aboveLeft, above, _mm_cmpeq_epi16(smallest, aboveError));
        return _mm_add_epi8(filtered, _mm_blendv_epi8(aboveOrCorner, left, _mm_cmpeq_epi16(smallest, leftError)));
    }

    static void paeth(const uint8_t* in, const uint8_t* above, uint8_t* out, const size_t width) {
        __m128i left = _mm_setzero_si128(), aboveLeft = left;
        for (size_t x = 0; x < width * Channels; x += Channels) {
            const __m128i top = loadWide(above + x);
            left = paethPixel(left, top, aboveLeft, loadWide(in + x));
            aboveLeft = top;
            storeWide(out + x, left);
        }
    }

    // every pixel waits for its left neighbor, a second row one pixel behind the first fills the waiting time
    static void paethPair(const uint8_t* in0, const uint8_t* in1, const uint8_t* above, uint8_t* out0, uint8_t* out1, const size_t width) {
        const __m128i zero = _mm_setzero_si128();
        __m128i aboveLeft0 = loadWide(above), left0 = paethPixel(zero, aboveLeft0, zero, loadWide(in0)), left1 = zero, aboveLeft1 = zero;
        storeWide(out0, left0);
        for (size_t x = Channels; x < width * Channels; x += Channels) {
            // the pixel above the second row stays in a register, reading back a fresh store is slow
            const __m128i above1 = left0, above0 = loadWide(above + x);
            left0 = paethPixel(left0, above0, aboveLeft0, loadWide(in0 + x));
            aboveLeft0 = above0;
            left1 = paethPixel(left1, above1, aboveLeft1, loadWide(in1 + x - Channels));
            aboveLeft1 = above1;
            storeWide(out0 + x, left0);
            storeWide(out1 + x - Channels, left1);
        }
        const size_t last = (width - 1) * Channels;
        storeWide(out1 + last, paethPixel(left1, left0, aboveLeft1, loadWide(in1 + last)));
    }
};

// decoder for plain 8-bit RGB and RGBA files, libpng inflates and filters one row at a time and needs twice as long
// "decode" returns false for anything unusual, libpng then decodes the file or reports the error
class PlainPngReader {
  public:
    explicit PlainPngReader(const string& imageFile) : file(std::fopen(imageFile.c_str(), "rb"), std::fclose), input(size_t{1} << 18) {
        if (file)
            std::setvbuf(file.get(), nullptr, _IOFBF, input.size());
    }

    int orientation = 1;

    bool decode(RowOutput& output) {
        if (!file || !readHeader())
            return false;
        while (!isChunk("IDAT"))
            if (!skipAncillaryChunk())
                return false;
        const int storedOrientation = orientation;
        output.start(width, height, channels, orientation);
        if (!(channels == 3 ? decodeRows<3>(output) : decodeRows<4>(output)) || !finishStream())
            return false;
        while (!isChunk("IEND"))
            if (!skipAncillaryChunk())
                return false;
        // the receiver got a different orientation
        return size == 0 && finishChunk() && !(output.strips() && orientation != storedOrientation);
    }

  private:
    struct Inflater {
        z_stream stream{};
        const bool ready = inflateInit(&stream) == Z_OK;
        Inflater() = default;
        Inflater(const Inflater&) = delete;
        Inflater& operator=(const Inflater&) = delete;
        ~Inflater() { inflateEnd(&stream); }
    };

    std::unique_ptr<std::FILE, decltype(&std::fclose)> file;
    std::vector<uint8_t> input;
    Inflater inflater;
    uint32_t width = 0, height = 0;
    int channels = 0;
    // the current chunk, "size" is the unread part of its data
    char name[4]{};
    uint32_t size = 0;
    uLong crc = 0;
    bool foundExif = false, dataEnded = false, streamEnded = false;

    bool isChunk(const char* wanted) const { return std::memcmp(name, wanted, sizeof(name)) == 0; }

    bool read(uint8_t* destination, const size_t bytes) { return std::fread(destination, 1, bytes, file.get()) == bytes; }

    bool readData(uint8_t* destination, const uint32_t bytes) {
        if (!read(destination, bytes))
            return false;
        crc = crc32(crc, destination, bytes);
        size -= bytes;
        return true;
    }

    bool startChunk() {
        uint8_t header[8];
        if (!read(header, sizeof(header)))
            return false;
        size = be32(header);
        std::memcpy(name, header + 4, sizeof(name));
        crc = crc32(0, header + 4, sizeof(name));
        return size <= PNG_UINT_31_MAX && std::ranges::all_of(name, [](const char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); });
    }

    bool finishChunk() {
        uint8_t stored[4];
        return read(stored, sizeof(stored)) && be32(stored) == crc;
    }

    bool readHeader() {
        uint8_t signature[8], header[13];
        if (!read(signature, sizeof(signature)) || png_sig_cmp(signature, 0, sizeof(signature)) != 0 || !startChunk() || !isChunk("IHDR") || size != sizeof(header) ||
            !readData(header, sizeof(header)) || !finishChunk())
            return false;
        width = be32(header);
        height = be32(header + 4);
        const uint8_t bits = header[8], color = header[9];
        channels = color == PNG_COLOR_TYPE_RGB ? 3 : 4;
        // compression, filter and interlace method
        const bool plain = bits == 8 && (color == PNG_COLOR_TYPE_RGB || color == PNG_COLOR_TYPE_RGB_ALPHA) && header[10] == 0 && header[11] == 0 && header[12] == PNG_INTERLACE_NONE;
        constexpr uint64_t maxBytes = 1u << 30;
        return plain && width > 0 && height > 0 && width <= PNG_USER_WIDTH_MAX && height <= PNG_USER_HEIGHT_MAX && static_cast<uint64_t>(width) * height * 4 <= maxBytes && inflater.ready &&
               startChunk();
    }

    // skips the current chunk and starts the next one
    bool skipAncillaryChunk() {
        constexpr uint32_t maxBytes = 1u << 20;
        const bool critical = (name[0] & 0x20) == 0;
        if (critical || size > maxBytes || isChunk("tRNS"))
            return false;
        std::vector<uint8_t> data(size);
        if (!readData(data.data(), size) || !finishChunk())
            return false;
        if (isChunk("eXIf") && !std::exchange(foundExif, true))
            orientation = exifOrientation(std::move(data));
        return startChunk();
    }

    // inflate copies its window on every call, joining the small IDAT chunks saves a third of its time
    bool fillInput() {
        uint32_t filled = 0;
        while (filled < input.size() && !dataEnded) {
            if (size == 0) {
                if (!finishChunk() || !startChunk())
                    return false;
                dataEnded = !isChunk("IDAT");
                continue;
            }
            const uint32_t bytes = std::min(size, static_cast<uint32_t>(input.size()) - filled);
            if (!readData(input.data() + filled, bytes))
                return false;
            filled += bytes;
        }
        inflater.stream.next_in = input.data();
        inflater.stream.avail_in = filled;
        return true;
    }

    bool inflateBytes(uint8_t* destination, const size_t bytes) {
        z_stream& stream = inflater.stream;
        stream.next_out = destination;
        stream.avail_out = static_cast<uInt>(bytes);
        while (stream.avail_out > 0 && !streamEnded) {
            if (stream.avail_in == 0 && !dataEnded && !fillInput())
                return false;
            const int status = inflate(&stream, Z_NO_FLUSH);
            streamEnded = status == Z_STREAM_END;
            if (status != Z_OK && !streamEnded)
                return false;
        }
        return stream.avail_out == 0;
    }

    // no data may follow the last row
    bool finishStream() {
        uint8_t extra = 0;
        if (!streamEnded && (inflateBytes(&extra, 1) || !streamEnded))
            return false;
        return inflater.stream.avail_in == 0 && (dataEnded || (fillInput() && inflater.stream.avail_in == 0));
    }

    template <int Channels>
    bool decodeRows(RowOutput& output) {
        using Filters = PngFilters<Channels>;
        constexpr uint32_t windowRows = 32;
        const size_t rowBytes = static_cast<size_t>(width) * Channels;
        // every row starts with its filter
        const size_t storedBytes = rowBytes + 1;
        std::vector<uint8_t> window((storedBytes * std::min(windowRows, height)) + Filters::spareBytes);
        std::vector<uint8_t> above(rowBytes + Filters::spareBytes), row(above.size()), nextRow(above.size());
        for (uint32_t first = 0; first < height; first += windowRows) {
            const uint32_t rows = std::min(windowRows, height - first);
            if (!inflateBytes(window.data(), storedBytes * rows))
                return false;
            for (uint32_t y = 0; y < rows; ++y) {
                const uint8_t* const stored = window.data() + (y * storedBytes);
                const uint8_t* const in = stored + 1;
                switch (*stored) {
                case PNG_FILTER_VALUE_NONE: std::copy_n(in, rowBytes, row.data()); break;
                case PNG_FILTER_VALUE_SUB: Filters::subtract(in, row.data(), width); break;
                case PNG_FILTER_VALUE_UP: Filters::up(in, above.data(), row.data(), width); break;
                case PNG_FILTER_VALUE_AVG: Filters::average(in, above.data(), row.data(), width); break;
                case PNG_FILTER_VALUE_PAETH:
                    if (y + 1 < rows && stored[storedBytes] == PNG_FILTER_VALUE_PAETH) {
                        Filters::paethPair(in, in + storedBytes, above.data(), row.data(), nextRow.data(), width);
                        output.write(row.data(), first + y);
                        ++y;
                        row.swap(nextRow);
                    } else
                        Filters::paeth(in, above.data(), row.data(), width);
                    break;
                default: return false;
                }
                output.write(row.data(), first + y);
                above.swap(row);
            }
        }
        return true;
    }
};

int pngOrientation(std::istream& file) {
    file.clear();
    file.seekg(8);
    return chunkOrientation(file, "eXIf", 4, [&file](char* name) -> std::optional<uint32_t> {
        uint8_t header[8];
        if (!readBytes(file, header, sizeof(header)))
            return std::nullopt;
        std::memcpy(name, header + 4, 4);
        return be32(header);
    });
}

struct TiffCloser {
    void operator()(TIFF* tiff) const { TIFFClose(tiff); }
};
using TiffPtr = std::unique_ptr<TIFF, TiffCloser>;

int keepFirstTiffError(TIFF*, void* message, const char*, const char* format, va_list arguments) {
    auto& text = *static_cast<string*>(message);
    if (text.empty()) {
        char buffer[512];
        std::vsnprintf(buffer, sizeof(buffer), format, arguments);
        text = buffer;
    }
    return 1;
}
int ignoreTiffWarning(TIFF*, void*, const char*, const char*, va_list) { return 1; }

// libtiff errors go to "message" instead of stderr
TiffPtr openTiff(const string& imageFile, string& message) {
    const std::unique_ptr<TIFFOpenOptions, decltype(&TIFFOpenOptionsFree)> options(TIFFOpenOptionsAlloc(), TIFFOpenOptionsFree);
    checkError(!options, "Unable to initialize the TIFF decoder");
    TIFFOpenOptionsSetErrorHandlerExtR(options.get(), keepFirstTiffError, &message);
    TIFFOpenOptionsSetWarningHandlerExtR(options.get(), ignoreTiffWarning, nullptr);
    return TiffPtr(TIFFOpenExt(imageFile.c_str(), "r", options.get()));
}

bool isDeflate(const uint16_t compression) { return compression == COMPRESSION_DEFLATE || compression == COMPRESSION_ADOBE_DEFLATE; }

struct TiffLayout {
    bool tiled = false;
    // the bundled libtiff has no zlib, its Deflate data is inflated here
    bool inflate = false;
    bool differences = false;
    // per pixel, always 1 for separate planes
    int samples = 1;
    uint32_t width = 0;
    uint32_t rows = 0;
    size_t rowBytes = 0;
};

// libtiff hides this tag when it was built without the codec
uint64_t tiffPredictor(TIFF* tiff) {
    const bool bigTiff = TIFFIsBigTIFF(tiff) != 0;
    const bool bigEndian = TIFFIsBigEndian(tiff) != 0;
    const auto read = [tiff](uint8_t* destination, const tmsize_t size) { return TIFFGetReadProc(tiff)(TIFFClientdata(tiff), destination, size) == size; };
    const auto number = [bigEndian](const uint8_t* bytes, const int size) {
        uint64_t value = 0;
        for (int i = 0; i < size; ++i)
            value = (value << 8) | bytes[bigEndian ? i : size - 1 - i];
        return value;
    };
    uint8_t buffer[20];
    const int countBytes = bigTiff ? 8 : 2;
    TIFFGetSeekProc(tiff)(TIFFClientdata(tiff), TIFFCurrentDirOffset(tiff), SEEK_SET);
    if (!read(buffer, countBytes))
        return PREDICTOR_NONE;
    for (uint64_t entries = number(buffer, countBytes); entries > 0 && read(buffer, bigTiff ? 20 : 12); --entries)
        if (number(buffer, 2) == TIFFTAG_PREDICTOR)
            return number(buffer + (bigTiff ? 12 : 8), 2);
    return PREDICTOR_NONE;
}

bool readTiffChunk(TIFF* tiff, const TiffLayout& layout, const uint32_t index, const uint32_t rows, std::vector<uint8_t>& raw, std::vector<uint8_t>& decoded) {
    const size_t wanted = layout.rowBytes * rows;
    if (!layout.inflate) {
        const auto read = layout.tiled ? TIFFReadEncodedTile : TIFFReadEncodedStrip;
        return read(tiff, index, decoded.data(), static_cast<tmsize_t>(wanted)) == static_cast<tmsize_t>(wanted);
    }
    const uint64_t rawBytes = TIFFGetStrileByteCount(tiff, index);
    if (rawBytes == 0 || rawBytes > TIFFGetSizeProc(tiff)(TIFFClientdata(tiff)))
        return false;
    raw.resize(static_cast<size_t>(rawBytes));
    const auto read = layout.tiled ? TIFFReadRawTile : TIFFReadRawStrip;
    if (read(tiff, index, raw.data(), static_cast<tmsize_t>(raw.size())) != static_cast<tmsize_t>(raw.size()))
        return false;
    uLongf size = static_cast<uLongf>(wanted);
    const int status = uncompress(decoded.data(), &size, raw.data(), static_cast<uLong>(raw.size()));
    if ((status != Z_OK && status != Z_BUF_ERROR) || size != wanted)
        return false;
    if (layout.differences)
        for (uint32_t y = 0; y < rows; ++y) {
            uint8_t* const row = decoded.data() + (y * layout.rowBytes);
            for (size_t i = layout.samples; i < layout.rowBytes; ++i)
                row[i] = static_cast<uint8_t>(row[i] + row[i - layout.samples]);
        }
    return true;
}

// 8-bit output of every sample value, three maps for a palette
std::array<std::array<uint8_t, 256>, 3> tiffSampleMaps(TIFF* tiff, const uint16_t photometric, const int bits, const string& imageFile) {
    std::array<std::array<uint8_t, 256>, 3> maps{};
    const int highest = (1 << bits) - 1;
    if (photometric != PHOTOMETRIC_PALETTE) {
        for (int value = 0; value <= highest; ++value)
            maps[0][value] = static_cast<uint8_t>((photometric == PHOTOMETRIC_MINISWHITE ? highest - value : value) * 255 / highest);
        maps[1] = maps[2] = maps[0];
        return maps;
    }
    uint16_t* colors[3]{};
    checkError(TIFFGetField(tiff, TIFFTAG_COLORMAP, &colors[0], &colors[1], &colors[2]) != 1, "Invalid TIFF image, its palette is missing: " + imageFile);
    // some old writers stored 8-bit values
    const bool wide =
        std::any_of(std::begin(colors), std::end(colors), [highest](const uint16_t* color) { return std::any_of(color, color + highest + 1, [](const uint16_t entry) { return entry > 255; }); });
    for (int channel = 0; channel < 3; ++channel)
        for (int value = 0; value <= highest; ++value)
            maps[channel][value] = static_cast<uint8_t>(wide ? colors[channel][value] >> 8 : colors[channel][value]);
    return maps;
}
} // namespace

Gray8BufferIO ImageDecoders::loadPng(const string& imageFile, int& orientation, const StripReceiver* receiver) {
    Gray8BufferIO image;
    {
        PlainPngReader reader(imageFile);
        RowOutput output(image, receiver);
        if (reader.decode(output)) {
            orientation = reader.orientation;
            return output.strips() ? Gray8BufferIO() : std::move(image);
        }
    }
    std::ifstream file(imageFile, std::ios::binary);
    PngReader reader;
    checkError(!reader.info, "Unable to initialize the PNG decoder");
    png_set_read_fn(reader.png, static_cast<std::istream*>(&file), readPngBytes);
    const bool complete = readPng(reader, image);
    checkError(!complete, "The PNG image is damaged (" + reader.message + "): " + imageFile);
    orientation = pngOrientation(file);
    return image;
}

Gray8BufferIO ImageDecoders::loadJpeg(const string& imageFile, const int orientation, const StripReceiver* receiver) {
    const std::unique_ptr<std::FILE, decltype(&std::fclose)> file(std::fopen(imageFile.c_str(), "rb"), std::fclose);
    checkError(!file, "Cannot open image: " + imageFile);
    JpegReader reader(file.get());
    Gray8BufferIO image;
    RowOutput output(image, receiver);
    const bool complete = readJpeg(reader, orientation, output);
    checkError(!complete, "The JPEG image is damaged (" + string(reader.message) + "): " + imageFile);
    return output.strips() ? Gray8BufferIO() : std::move(image);
}

Gray8BufferIO ImageDecoders::loadBmp(const string& imageFile) {
    std::ifstream file(imageFile, std::ios::binary);
    const string invalid = "Invalid BMP image: " + imageFile;
    uint8_t header[54]{};
    checkError(!readBytes(file, header, 26), invalid);
    const uint32_t pixelOffset = le32(header + 10);
    const uint32_t infoBytes = le32(header + 14);
    // the 12 byte OS/2 header has 16-bit dimensions and 3 byte palette entries
    const bool os2 = infoBytes == 12;
    checkError(!os2 && (infoBytes < 40 || !readBytes(file, header + 26, 28)), invalid);
    const int64_t width = os2 ? le16(header + 18) : static_cast<int32_t>(le32(header + 18));
    const int64_t signedHeight = os2 ? le16(header + 20) : static_cast<int32_t>(le32(header + 22));
    const bool topDown = signedHeight < 0;
    const int64_t height = topDown ? -signedHeight : signedHeight;
    const int bits = le16(header + (os2 ? 24 : 28));
    const uint32_t compression = os2 ? 0 : le32(header + 30);
    const bool masked = compression == 3 || compression == 6;
    checkError(compression != 0 && !masked, "Unsupported compressed BMP image, save it uncompressed: " + imageFile);
    checkError((bits != 1 && bits != 4 && bits != 8 && bits != 16 && bits != 24 && bits != 32) || (masked && bits != 16 && bits != 32), invalid);
    checkError(width <= 0 || height <= 0 || height > std::numeric_limits<int32_t>::max(), invalid);
    InternalUtils::checkImageDimensions(static_cast<unsigned int>(height), static_cast<unsigned int>(width));

    std::array<std::array<uint8_t, 4>, 256> palette{};
    std::array<BitField, 3> fields{BitField(bits == 16 ? 0x7C00 : 0xFF0000), BitField(bits == 16 ? 0x3E0 : 0xFF00), BitField(bits == 16 ? 0x1F : 0xFF)};
    if (masked) {
        // newer headers keep the masks at the same position
        uint8_t masks[12];
        checkError(!readBytes(file, masks, sizeof(masks)), invalid);
        for (int channel = 0; channel < 3; ++channel)
            fields[channel] = BitField(le32(masks + (4 * channel)));
    } else if (bits <= 8) {
        const uint32_t entryBytes = os2 ? 3 : 4;
        const uint32_t paletteOffset = 14 + infoBytes;
        const uint32_t declared = os2 ? 0 : le32(header + 46);
        const uint32_t stored = pixelOffset > paletteOffset ? (pixelOffset - paletteOffset) / entryBytes : 0;
        // colors after a short palette stay black
        const uint32_t entries = std::min({declared ? declared : 1u << bits, 1u << bits, stored});
        file.seekg(paletteOffset);
        for (uint32_t entry = 0; entry < entries; ++entry)
            checkError(!readBytes(file, palette[entry].data(), entryBytes), invalid);
    }

    const size_t rowBytes = ((static_cast<size_t>(width) * bits + 31) / 32) * 4;
    const string incomplete = "The BMP image is incomplete: " + imageFile;
    const std::streamoff fileBytes = file.seekg(0, std::ios::end).tellg();
    checkError(fileBytes - pixelOffset < static_cast<std::streamoff>(rowBytes) * height, incomplete);
    std::vector<uint8_t> row(rowBytes);
    Gray8BufferIO image(static_cast<unsigned int>(width), static_cast<unsigned int>(height), 1, 3);
    file.seekg(pixelOffset);
    for (int64_t line = 0; line < height; ++line) {
        checkError(!readBytes(file, row.data(), rowBytes), incomplete);
        const unsigned int y = static_cast<unsigned int>(topDown ? line : height - 1 - line);
        uint8_t* const red = image.data(0, y, 0, 0);
        uint8_t* const green = image.data(0, y, 0, 1);
        uint8_t* const blue = image.data(0, y, 0, 2);
        if (bits <= 8) {
            for (int64_t x = 0; x < width; ++x) {
                const auto& color = palette[packedSample(row.data(), static_cast<size_t>(x), bits)];
                red[x] = color[2];
                green[x] = color[1];
                blue[x] = color[0];
            }
        } else if (bits == 24 || (bits == 32 && !masked)) {
            const int step = bits / 8;
            for (int64_t x = 0; x < width; ++x) {
                const uint8_t* const pixel = row.data() + (x * step);
                red[x] = pixel[2];
                green[x] = pixel[1];
                blue[x] = pixel[0];
            }
        } else {
            for (int64_t x = 0; x < width; ++x) {
                const uint32_t pixel = bits == 16 ? le16(row.data() + (2 * x)) : le32(row.data() + (4 * x));
                red[x] = fields[0].value(pixel);
                green[x] = fields[1].value(pixel);
                blue[x] = fields[2].value(pixel);
            }
        }
    }
    return image;
}

Gray8BufferIO ImageDecoders::loadTiff(const string& imageFile, int& orientation) {
    string message;
    const TiffPtr tiff = openTiff(imageFile, message);
    const auto fail = [&](const string& reason) { throw std::runtime_error(reason + (message.empty() ? "" : " (" + message + ")") + ": " + imageFile); };
    if (!tiff)
        fail("Invalid TIFF image");
    uint32_t width = 0, height = 0;
    uint16_t bits = 1, samplesPerPixel = 1, photometric = PHOTOMETRIC_MINISBLACK, planar = PLANARCONFIG_CONTIG, compression = COMPRESSION_NONE, storedOrientation = ORIENTATION_TOPLEFT;
    TIFFGetField(tiff.get(), TIFFTAG_IMAGEWIDTH, &width);
    TIFFGetField(tiff.get(), TIFFTAG_IMAGELENGTH, &height);
    TIFFGetFieldDefaulted(tiff.get(), TIFFTAG_BITSPERSAMPLE, &bits);
    TIFFGetFieldDefaulted(tiff.get(), TIFFTAG_SAMPLESPERPIXEL, &samplesPerPixel);
    TIFFGetField(tiff.get(), TIFFTAG_PHOTOMETRIC, &photometric);
    TIFFGetFieldDefaulted(tiff.get(), TIFFTAG_PLANARCONFIG, &planar);
    TIFFGetFieldDefaulted(tiff.get(), TIFFTAG_COMPRESSION, &compression);
    TIFFGetFieldDefaulted(tiff.get(), TIFFTAG_ORIENTATION, &storedOrientation);
    orientation = storedOrientation >= 1 && storedOrientation <= 8 ? storedOrientation : 1;
    checkSampleBits(bits);
    InternalUtils::checkImageDimensions(height, width);
    InternalUtils::checkedElements(static_cast<int>(height), static_cast<int>(width), std::max<int>(samplesPerPixel, 1));

    TiffLayout layout;
    layout.inflate = !TIFFIsCODECConfigured(compression);
    if (layout.inflate && !isDeflate(compression)) {
        const TIFFCodec* codec = TIFFFindCODEC(compression);
        throw std::runtime_error("Unsupported TIFF compression " + (codec ? string(codec->name) : std::to_string(compression)) + ", save the image without compression or with LZW: " + imageFile);
    }
    // libtiff already complained about the missing codec
    if (layout.inflate)
        message.clear();
    const bool palette = photometric == PHOTOMETRIC_PALETTE;
    const bool directSamples = (photometric <= PHOTOMETRIC_RGB || (palette && samplesPerPixel == 1)) && std::has_single_bit(bits);
    if (!directSamples) {
        // CMYK, YCbCr and Lab need the color conversion of libtiff
        checkError(layout.inflate, "Unsupported TIFF image, Deflate compression is supported only for grayscale, RGB and palette colors: " + imageFile);
        char reason[1024]{};
        if (!TIFFRGBAImageOK(tiff.get(), reason))
            fail("Unsupported TIFF color layout, " + string(reason));
        // the caller applies the orientation
        TIFFSetField(tiff.get(), TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
        std::vector<uint32_t> raster(static_cast<size_t>(width) * height);
        if (!TIFFReadRGBAImageOriented(tiff.get(), width, height, raster.data(), ORIENTATION_TOPLEFT, 1))
            fail("The TIFF image is damaged");
        Gray8BufferIO image(width, height, 1, 3);
        uint8_t* const channels[3]{image.data(0, 0, 0, 0), image.data(0, 0, 0, 1), image.data(0, 0, 0, 2)};
        for (size_t i = 0; i < raster.size(); ++i) {
            channels[0][i] = static_cast<uint8_t>(TIFFGetR(raster[i]));
            channels[1][i] = static_cast<uint8_t>(TIFFGetG(raster[i]));
            channels[2][i] = static_cast<uint8_t>(TIFFGetB(raster[i]));
        }
        return image;
    }

    const bool separate = planar == PLANARCONFIG_SEPARATE;
    layout.tiled = TIFFIsTiled(tiff.get()) != 0;
    layout.samples = separate ? 1 : samplesPerPixel;
    layout.width = width;
    if (layout.tiled) {
        TIFFGetField(tiff.get(), TIFFTAG_TILEWIDTH, &layout.width);
        TIFFGetField(tiff.get(), TIFFTAG_TILELENGTH, &layout.rows);
    } else {
        TIFFGetFieldDefaulted(tiff.get(), TIFFTAG_ROWSPERSTRIP, &layout.rows);
        layout.rows = std::min(layout.rows, height);
    }
    InternalUtils::checkImageDimensions(layout.rows, layout.width);
    InternalUtils::checkedElements(static_cast<int>(layout.rows), static_cast<int>(layout.width), layout.samples);
    layout.rowBytes = ((static_cast<size_t>(layout.width) * layout.samples * bits) + 7) / 8;
    if (layout.inflate) {
        const uint64_t predictor = tiffPredictor(tiff.get());
        layout.differences = predictor == PREDICTOR_HORIZONTAL;
        if (predictor > PREDICTOR_HORIZONTAL || (layout.differences && bits != 8))
            fail("Unsupported TIFF predictor");
    }

    const auto maps = tiffSampleMaps(tiff.get(), photometric, bits, imageFile);
    const bool mapped = palette || bits < 8 || photometric == PHOTOMETRIC_MINISWHITE;
    Gray8BufferIO image(width, height, 1, palette ? 3 : samplesPerPixel);
    std::vector<uint8_t> raw;
    std::vector<uint8_t> decoded(layout.rowBytes * layout.rows);
    for (int plane = 0; plane < (separate ? samplesPerPixel : 1); ++plane)
        for (uint32_t top = 0; top < height; top += layout.rows)
            for (uint32_t left = 0; left < width; left += layout.width) {
                const uint32_t rows = std::min(layout.rows, height - top);
                const uint32_t index = layout.tiled ? TIFFComputeTile(tiff.get(), left, top, 0, static_cast<uint16_t>(plane)) : TIFFComputeStrip(tiff.get(), top, static_cast<uint16_t>(plane));
                if (!readTiffChunk(tiff.get(), layout, index, layout.tiled ? layout.rows : rows, raw, decoded))
                    fail("The TIFF image is damaged");
                const uint32_t columns = std::min(layout.width, width - left);
                for (uint32_t y = 0; y < rows; ++y) {
                    const uint8_t* const source = decoded.data() + (y * layout.rowBytes);
                    for (int sample = 0; sample < (palette ? 3 : layout.samples); ++sample) {
                        uint8_t* const output = image.data(left, top + y, 0, static_cast<unsigned int>(plane + sample));
                        const auto& map = maps[palette ? sample : 0];
                        const size_t first = palette ? 0 : sample;
                        if (mapped)
                            for (uint32_t x = 0; x < columns; ++x)
                                output[x] = map[packedSample(source, (static_cast<size_t>(x) * layout.samples) + first, bits)];
                        else
                            for (uint32_t x = 0; x < columns; ++x)
                                output[x] = source[(static_cast<size_t>(x) * layout.samples) + first];
                    }
                }
            }
    return image;
}

int ImageDecoders::webpOrientation(std::istream& file) {
    file.clear();
    file.seekg(12);
    // chunks start at even positions
    return chunkOrientation(file, "EXIF", 0, [&file](char* name) -> std::optional<uint32_t> {
        uint8_t header[8];
        if (!readBytes(file, header, sizeof(header)))
            return std::nullopt;
        std::memcpy(name, header, 4);
        const uint32_t size = le32(header + 4);
        return size + (size & 1);
    });
}

size_t ImageDecoders::pixelCount(const string& imageFile) {
    std::ifstream file(imageFile, std::ios::binary);
    uint8_t header[26];
    if (!readBytes(file, header, sizeof(header)))
        return 0;
    const auto product = [](const uint32_t width, const uint32_t height) { return static_cast<size_t>(width) * height; };
    if (std::memcmp(header, "\x89PNG\r\n\x1a\n", 8) == 0)
        return product(be32(header + 16), be32(header + 20));
    if (header[0] == 'B' && header[1] == 'M' && le32(header + 14) >= 40)
        return product(le32(header + 18), static_cast<uint32_t>(std::abs(static_cast<int64_t>(static_cast<int32_t>(le32(header + 22))))));
    if (header[0] != 0xFF || header[1] != 0xD8)
        return 0;
    file.seekg(2);
    for (uint8_t segment[9]; readBytes(file, segment, sizeof(segment)) && segment[0] == 0xFF;) {
        const uint8_t marker = segment[1];
        if (marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC)
            return product((segment[7] << 8) | segment[8], (segment[5] << 8) | segment[6]);
        file.seekg(((segment[2] << 8) | segment[3]) + 2 - static_cast<int>(sizeof(segment)), std::ios::cur);
    }
    return 0;
}

bool ImageDecoders::jpegStoresRgb(const uint8_t* jpeg, const size_t size) {
    int adobeTransform = -1;
    for (size_t position = 2; position + 4 <= size && jpeg[position] == 0xFF;) {
        const uint8_t marker = jpeg[position + 1];
        if (marker == 0xFF) {
            ++position;
            continue;
        }
        const size_t length = (static_cast<size_t>(jpeg[position + 2]) << 8) | jpeg[position + 3];
        const uint8_t* const segment = jpeg + position + 4;
        if (length < 2 || position + 2 + length > size)
            return false;
        if (marker == 0xE0 && length >= 7 && std::memcmp(segment, "JFIF", 5) == 0)
            return false;
        if (marker == 0xEE && length >= 14 && std::memcmp(segment, "Adobe", 5) == 0)
            adobeTransform = segment[11];
        const bool frameHeader = marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC;
        if (frameHeader) {
            if (length < 17 || segment[5] != 3)
                return false;
            if (adobeTransform >= 0)
                return adobeTransform == 0;
            return segment[6] == 'R' && segment[9] == 'G' && segment[12] == 'B';
        }
        position += 2 + length;
    }
    return false;
}
