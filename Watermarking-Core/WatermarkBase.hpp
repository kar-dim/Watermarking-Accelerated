#pragma once

#include "buffer.hpp"
#include "CheckedSize.hpp"
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

// delay the GPU read until the caller checks the result
class EmbedMark {
  public:
    EmbedMark() = default;
#if defined(_USE_GPU_)
    explicit EmbedMark(const SumBuffer& embedSums) : sums(embedSums.clone()) {}
    bool added() const {
        uint64_t values[4] = {};
        sums.toHost(values);
        return values[2] == 0;
    }

  private:
    SumBuffer sums;
#else
    explicit EmbedMark(const bool added) : addedWatermark(added) {}
    bool added() const { return addedWatermark; }

  private:
    bool addedWatermark = false;
#endif
};

/*!
 *  \brief  Base class for watermark computation and detection
 *  \author Dimitris Karatzas
 */
class WatermarkBase {
  protected:
    int baseRows, baseCols, totalPixels;
    WatermarkBuffer randomMatrix;
    float strengthFactor;
    float strengthNumerator;

  public:
    // rows x cols watermark of password, from generateWatermark or matching object
    WatermarkBase(const int rows, const int cols, WatermarkBuffer watermark, const float psnr)
        : baseRows(rows), baseCols(cols), totalPixels(InternalUtils::checkedElements(rows, cols)), randomMatrix(std::move(watermark)), strengthFactor(computeStrengthFactor(psnr)),
          strengthNumerator(strengthFactor * std::sqrt(static_cast<float>(totalPixels))) {}

    WatermarkBase(const WatermarkBase&) = delete;
    WatermarkBase(WatermarkBase&&) = delete;
    WatermarkBase& operator=(const WatermarkBase&) = delete;
    WatermarkBase& operator=(WatermarkBase&&) = delete;

    virtual ~WatermarkBase() = default;

    // layout of 8-bit embedding output, column-major for images, row-major for video
    enum class Layout { ColMajor, RowMajor };

    // RGB embedding: watermark from luma added to each channel of 8-bit planar image
    virtual void makeWatermark(const ImageBuffer& inputGrayImage, const ImageOutputBuffer& inputImage, ImageOutputBuffer& output) = 0;

    // grayscale embedding: watermark added to luma and written in outputLayout
    virtual void makeWatermark(const ImageBuffer& inputGrayImage, ImageOutputBuffer& output, const Layout outputLayout) = 0;

    virtual float detectWatermark(const ImageBuffer& inputImage) = 0;

#if defined(_USE_OPENCL_)
    // the GPU writes the correlation until the event completes, it must stay at the same address
    virtual cl::Event startDetection(const ImageBuffer& inputImage, float& correlation) = 0;
#endif

    virtual EmbedMark embedMark() const = 0;

    virtual uint64_t skippedEmbeds() const = 0;

    // watermark: rows x cols standard normal values generated with ChaCha20 and Box-Muller
    // implementation lives in cpp file, nvcc hangs when parsing generation in header
    static WatermarkBuffer generateWatermark(const std::string& watermarkPassword, const int rows, const int cols);

    // PSNR affects only strength, updates do not regenerate watermark or workspaces
    void updatePsnr(const float psnr) {
        strengthFactor = computeStrengthFactor(psnr);
        strengthNumerator = strengthFactor * std::sqrt(static_cast<float>(totalPixels));
    }

  private:
    static inline float computeStrengthFactor(const float psnr) { return 255.0f / std::sqrt(std::pow(10.0f, psnr / 10.0f)); }
};
