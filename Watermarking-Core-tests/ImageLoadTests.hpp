#pragma once
#include <cstdint>
#include <filesystem>
#include <vector>

/*!
 * \brief Checks of the fast image loading paths, recycled image buffers, memory pool sizes and new file saves
 * \author Dimitris Karatzas
 */

namespace {
std::vector<uint8_t> noisePixels(const size_t count) {
    std::vector<uint8_t> pixels(count);
    uint32_t state = 91;
    for (size_t i = 0; i < count; ++i) {
        state = (state * 1664525u) + 1013904223u;
        // a slope with noise, every predictor gets positive and negative differences
        pixels[i] = static_cast<uint8_t>((i / 5) + (state >> 27));
    }
    return pixels;
}

void appendPngChunk(std::vector<uint8_t>& png, const char* type, const std::vector<uint8_t>& data) {
    std::vector<uint8_t> chunk(type, type + 4);
    append(chunk, data);
    const auto appendBigEndian = [&](const uint32_t value) {
        for (int shift = 24; shift >= 0; shift -= 8)
            png.push_back(static_cast<uint8_t>(value >> shift));
    };
    appendBigEndian(static_cast<uint32_t>(data.size()));
    append(png, chunk);
    appendBigEndian(static_cast<uint32_t>(crc32(0, chunk.data(), static_cast<uInt>(chunk.size()))));
}

// filters 0 to 4 for all rows, 5 changes the filter with every row
std::vector<uint8_t> filteredPng(const std::vector<uint8_t>& pixels, const int width, const int height, const int channels, const int filter, const size_t chunkBytes) {
    const size_t rowBytes = static_cast<size_t>(width) * channels;
    std::vector<uint8_t> rows;
    for (int y = 0; y < height; ++y) {
        const int rowFilter = filter == 5 ? (y * 3) % 5 : filter;
        rows.push_back(static_cast<uint8_t>(rowFilter));
        for (size_t x = 0; x < rowBytes; ++x) {
            const size_t position = (y * rowBytes) + x;
            const int left = x >= static_cast<size_t>(channels) ? pixels[position - channels] : 0;
            const int up = y > 0 ? pixels[position - rowBytes] : 0;
            const int corner = y > 0 && x >= static_cast<size_t>(channels) ? pixels[position - rowBytes - channels] : 0;
            const int toLeft = std::abs(up - corner), toUp = std::abs(left - corner), toCorner = std::abs(left + up - (2 * corner));
            const int paeth = toLeft <= toUp && toLeft <= toCorner ? left : toUp <= toCorner ? up : corner;
            const std::array<int, 5> predicted{0, left, up, (left + up) / 2, paeth};
            rows.push_back(static_cast<uint8_t>(pixels[position] - predicted[rowFilter]));
        }
    }
    uLongf size = compressBound(static_cast<uLong>(rows.size()));
    std::vector<uint8_t> compressed(size);
    EXPECT_EQ(compress2(compressed.data(), &size, rows.data(), static_cast<uLong>(rows.size()), 6), Z_OK);
    compressed.resize(size);
    std::vector<uint8_t> png{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'}, header;
    for (const int value : {width, height})
        append(header, {static_cast<uint8_t>(value >> 24), static_cast<uint8_t>(value >> 16), static_cast<uint8_t>(value >> 8), static_cast<uint8_t>(value)});
    append(header, {8, static_cast<uint8_t>(channels == 4 ? 6 : 2), 0, 0, 0});
    appendPngChunk(png, "IHDR", header);
    for (size_t first = 0; first < compressed.size(); first += chunkBytes)
        appendPngChunk(png, "IDAT", {compressed.begin() + first, compressed.begin() + std::min(first + chunkBytes, compressed.size())});
    appendPngChunk(png, "IEND", {});
    return png;
}

std::vector<float> hostLuma(const ImageFileBuffer& image) {
#if defined(_USE_GPU_)
    std::vector<float> luma(static_cast<size_t>(image.rows) * image.cols);
    image.image.toHost(luma.data());
    return luma;
#else
    const auto& gray = image.image.getGray();
    return {gray.data(), gray.data() + gray.size()};
#endif
}
} // namespace

TEST_F(WatermarkTest, LoadsEveryPngFilterChunkSizeAndShape) {
    const fs::path path = tempDir / "filtered.png";
    for (const int channels : {3, 4})
        for (const auto [width, height] : {
                 std::pair{3,   9 },
                 std::pair{9,   3 },
                 std::pair{5,   70},
                 std::pair{83,  61},
                 std::pair{211, 97}
        }) {
            const std::vector<uint8_t> pixels = noisePixels(static_cast<size_t>(width) * height * channels);
            for (int filter = 0; filter <= 5; ++filter)
                for (const size_t chunkBytes : {size_t{1}, size_t{100}, size_t{1} << 20}) {
                    if (chunkBytes == 1 && width > 9)
                        continue;
                    SCOPED_TRACE(std::format("{}x{}x{} filter {} chunks {}", width, height, channels, filter, chunkBytes));
                    writeBytes(path, filteredPng(pixels, width, height, channels, filter, chunkBytes));
                    const OriginalPixelData loaded = loadedPixels(path);
                    ASSERT_EQ(loaded.width, width);
                    ASSERT_EQ(loaded.height, height);
                    ASSERT_EQ(loaded.channels, channels);
                    EXPECT_TRUE(loaded.pixels == pixels);
                }
        }
}

TEST_F(WatermarkTest, RejectsDamagedPlainPngs) {
    constexpr int width = 83, height = 61;
    const std::vector<uint8_t> valid = filteredPng(noisePixels(static_cast<size_t>(width) * height * 3), width, height, 3, 4, 500);
    const fs::path path = tempDir / "damaged.png";
    for (const size_t position : {valid.size() / 3, valid.size() / 2, valid.size() - 40}) {
        std::vector<uint8_t> damaged = valid;
        damaged[position] ^= 0x10;
        writeBytes(path, damaged);
        EXPECT_THROW(loadedPixels(path), std::runtime_error) << position;
        writeBytes(path, {valid.begin(), valid.begin() + static_cast<ptrdiff_t>(position)});
        EXPECT_THROW(loadedPixels(path), std::runtime_error) << position;
    }
}

// batches load on one thread per image, detection keeps only the luma and the CPU backend writes into the previous image
TEST_F(WatermarkTest, BatchLoadsMatchWholeImagesInAnyOrder) {
    std::vector<fs::path> files{colorImage, grayImage, alphaImage, exifImage};
    constexpr int width = 90, height = 150;
    const std::vector<uint8_t> displayed = jpegTestPattern(width, height, 3);
    for (int orientation = 1; orientation <= 8; ++orientation) {
        files.push_back(tempDir / std::format("strip_{}.jpg", orientation));
        writeOrientedJpeg(files.back(), displayed, width, height, 3, orientation);
    }
    files.push_back(tempDir / "strip.png");
    writeBytes(files.back(), filteredPng(noisePixels(static_cast<size_t>(width) * height * 3), width, height, 3, 5, 4000));
    for (const bool lumaOnly : {false, true}) {
        ImageFileBuffer recycled;
        for (size_t i = 0; i < files.size() * 2; ++i) {
            // the second round visits the files in another order
            const fs::path& file = files[i < files.size() ? i : (i * 5) % files.size()];
            SCOPED_TRACE(std::format("{} lumaOnly {}", file.string(), lumaOnly));
            const ImageFileBuffer expected = InternalUtils::loadImage(file.string());
            recycled = InternalUtils::loadImage(file.string(), false, false, lumaOnly, std::move(recycled));
            ASSERT_EQ(recycled.rows, expected.rows);
            ASSERT_EQ(recycled.cols, expected.cols);
            EXPECT_EQ(recycled.isRGB, expected.isRGB && !lumaOnly);
            EXPECT_TRUE(recycled.alphaChannel == expected.alphaChannel);
            EXPECT_TRUE(hostLuma(recycled) == hostLuma(expected));
#if defined(_USE_EIGEN_)
            if (recycled.isRGB)
                for (int channel = 0; channel < 3; ++channel)
                    EXPECT_TRUE((recycled.rgbImage.getRGB()[channel] == expected.rgbImage.getRGB()[channel]).all());
#endif
        }
    }
}

// the CPU backend keeps the watermark of the previous size
TEST_F(WatermarkTest, AlternatingImageSizesMatchSeparateSessions) {
    constexpr int longSide = 160, shortSide = 96;
    std::vector<fs::path> files;
    for (const auto [width, height] : {
             std::pair{longSide,  shortSide},
             std::pair{shortSide, longSide },
             std::pair{shortSide, shortSide}
    }) {
        files.push_back(tempDir / std::format("size_{}x{}.png", width, height));
        writeBytes(files.back(), filteredPng(noisePixels(static_cast<size_t>(width) * height * 3), width, height, 3, 2, 4000));
    }
    std::vector<SessionPixelData> embedded;
    std::vector<float> correlations;
    for (const auto& file : files) {
        ImageHandle separate = createImageSession(defaultPassword, defaultP, defaultPsnr);
        loadImage(separate.get(), file.string());
        correlations.push_back(detectLoadedImage(separate.get()));
        embedded.push_back(embedAndRead(separate.get()));
    }
    ImageHandle shared = createImageSession(defaultPassword, defaultP, defaultPsnr);
    for (const int index : {0, 1, 0, 1, 1, 2, 0, 2, 1}) {
        SCOPED_TRACE(index);
        const PreloadedHandle image = InternalUtils::preloadImageSerial(files[index].string());
        InternalUtils::exchangePreloadedImage(shared.get(), image);
        EXPECT_EQ(detectLoadedImage(shared.get()), correlations[index]);
        EXPECT_TRUE(embedAndRead(shared.get()).pixels == embedded[index].pixels);
    }
    // a new strength must reach the kept watermark too
    updateSessionParams(shared.get(), defaultP, defaultPsnr + 10.0f);
    ImageHandle separate = createImageSession(defaultPassword, defaultP, defaultPsnr + 10.0f);
    loadImage(separate.get(), files[0].string());
    const PreloadedHandle image = InternalUtils::preloadImageSerial(files[0].string());
    InternalUtils::exchangePreloadedImage(shared.get(), image);
    EXPECT_TRUE(embedAndRead(shared.get()).pixels == embedAndRead(separate.get()).pixels);
}

TEST_F(WatermarkTest, ReadsPixelCountsFromImageHeaders) {
    constexpr int width = 45, height = 70;
    const std::vector<uint8_t> pixels = jpegTestPattern(width, height, 3);
    const fs::path png = tempDir / "size.png", jpeg = tempDir / "size.jpg", bmp = tempDir / "size.bmp", other = tempDir / "size.txt";
    writeBytes(png, filteredPng(pixels, width, height, 3, 0, 1000));
    writeOrientedJpeg(jpeg, pixels, width, height, 3, 6);
    writeNoiseBmp(bmp, width, height);
    writeBytes(other, {'t', 'e', 'x', 't'});
    for (const auto& path : {png, jpeg, bmp})
        EXPECT_EQ(ImageDecoders::pixelCount(path.string()), static_cast<size_t>(width) * height) << path;
    for (const auto& path : {other, tempDir / "missing.png"})
        EXPECT_EQ(ImageDecoders::pixelCount(path.string()), 0u) << path;
}

TEST_F(WatermarkTest, NewFileSavesCreateFoldersAndNeverReplaceFiles) {
    const fs::path output = tempDir / "new folder" / "saved.png";
    ImageSaver saver(2);
    loadImage(session.get(), colorImage.string());
    embedImage(session.get());
    saver.saveNewFile(session.get(), output.string(), 1);
    auto results = saver.finish();
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].error, "");
    const std::vector<uint8_t> first = readBytes(output);
    EXPECT_FALSE(first.empty());

    loadImage(session.get(), exifImage.string());
    embedImage(session.get());
    saver.saveNewFile(session.get(), output.string(), 2);
    results = saver.finish();
    ASSERT_EQ(results.size(), 1u);
    EXPECT_NE(results[0].error, "");
    EXPECT_TRUE(readBytes(output) == first);
    // no temporary files stay behind
    EXPECT_EQ(std::distance(fs::directory_iterator(output.parent_path()), fs::directory_iterator()), 1);
}

TEST(MemoryPoolTest, PooledSizesAreStableAndShared) {
    using namespace InternalUtils;
    EXPECT_EQ(pooledSize(0), 256u);
    for (size_t bytes = 1; bytes < (size_t{1} << 40); bytes += (bytes / 7) + 1) {
        const size_t pooled = pooledSize(bytes);
        ASSERT_GE(pooled, bytes);
        ASSERT_LE(pooled - bytes, std::max<size_t>(bytes / 2, 256));
        ASSERT_EQ(pooledSize(pooled), pooled);
    }
    constexpr size_t power = size_t{1} << 26;
    EXPECT_EQ(pooledSize(power + 1), power / 2 * 3);
    EXPECT_EQ(pooledSize((power / 2 * 3) + 1), power * 2);
}

TEST(WarmUpTest, PreparesDevicesAndIgnoresInvalidOnes) {
    warmUpDevice(0, 5);
    warmUpDevice(99999, 3);
    ASSERT_TRUE(initializeEnvironment(0));
    ImageHandle image = createImageSession(defaultPassword, 5, defaultPsnr);
    loadImage(image.get(), colorImage.string());
    embedImage(image.get());
    EXPECT_TRUE(embedAddedWatermark(image.get()));
}
