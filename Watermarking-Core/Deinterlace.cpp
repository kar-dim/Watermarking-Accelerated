#include "AvUtil.hpp"
#include "Deinterlace.hpp"
#include "simd.hpp"
#include "video_defines.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>
#include <utility>

extern "C" {
#include "libavcodec/defs.h"
#include "libavutil/buffer.h"
#include "libavutil/common.h"
#include "libavutil/frame.h"
#include "libavutil/imgutils.h"
#include "libavutil/pixdesc.h"
#include "libavutil/pixfmt.h"
}

/*!
 *  \brief  CPU version of the deinterlace_plane OpenCL kernel (AVX2 or AVX-512)
 *  \author Dimitris Karatzas
 */
namespace video_utils {
namespace {
#if defined(__AVX512F__)
using IntVec = __m512i;
constexpr int lanes = 16;
inline IntVec load(const int32_t* source) { return _mm512_loadu_si512(source); }
inline void store(int32_t* destination, const IntVec value) { _mm512_storeu_si512(destination, value); }
inline IntVec broadcast(const int value) { return _mm512_set1_epi32(value); }
inline IntVec add(const IntVec a, const IntVec b) { return _mm512_add_epi32(a, b); }
inline IntVec sub(const IntVec a, const IntVec b) { return _mm512_sub_epi32(a, b); }
inline IntVec mul(const IntVec a, const IntVec b) { return _mm512_mullo_epi32(a, b); }
inline IntVec min(const IntVec a, const IntVec b) { return _mm512_min_epi32(a, b); }
inline IntVec max(const IntVec a, const IntVec b) { return _mm512_max_epi32(a, b); }
inline IntVec abs(const IntVec value) { return _mm512_abs_epi32(value); }
inline IntVec shiftLeft(const IntVec value, const int bits) { return _mm512_sll_epi32(value, _mm_cvtsi32_si128(bits)); }
inline IntVec shiftRight(const IntVec value, const int bits) { return _mm512_srl_epi32(value, _mm_cvtsi32_si128(bits)); }
inline bool allZero(const IntVec value) { return _mm512_test_epi32_mask(value, value) == 0; }
inline IntVec selectLess(const IntVec a, const IntVec b, const IntVec less, const IntVec otherwise) { return _mm512_mask_mov_epi32(otherwise, _mm512_cmplt_epi32_mask(a, b), less); }
#else
using IntVec = __m256i;
constexpr int lanes = 8;
inline IntVec load(const int32_t* source) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source)); }
inline void store(int32_t* destination, const IntVec value) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(destination), value); }
inline IntVec broadcast(const int value) { return _mm256_set1_epi32(value); }
inline IntVec add(const IntVec a, const IntVec b) { return _mm256_add_epi32(a, b); }
inline IntVec sub(const IntVec a, const IntVec b) { return _mm256_sub_epi32(a, b); }
inline IntVec mul(const IntVec a, const IntVec b) { return _mm256_mullo_epi32(a, b); }
inline IntVec min(const IntVec a, const IntVec b) { return _mm256_min_epi32(a, b); }
inline IntVec max(const IntVec a, const IntVec b) { return _mm256_max_epi32(a, b); }
inline IntVec abs(const IntVec value) { return _mm256_abs_epi32(value); }
inline IntVec shiftLeft(const IntVec value, const int bits) { return _mm256_sll_epi32(value, _mm_cvtsi32_si128(bits)); }
inline IntVec shiftRight(const IntVec value, const int bits) { return _mm256_srl_epi32(value, _mm_cvtsi32_si128(bits)); }
inline bool allZero(const IntVec value) { return _mm256_testz_si256(value, value) != 0; }
inline IntVec selectLess(const IntVec a, const IntVec b, const IntVec less, const IntVec otherwise) { return _mm256_blendv_epi8(otherwise, less, _mm256_cmpgt_epi32(b, a)); }
#endif

constexpr int maxSlant = 2;
constexpr int rowPadding = maxSlant + 1;

struct Component {
    int step;
    int shift;
    int depth;
    int width;
    int height;
};

// constant steps let the compiler vectorize
template <typename Sample, typename Loop>
void forStep(const Component& component, const Loop& loop) {
    if (component.step == sizeof(Sample))
        loop(std::integral_constant<int, sizeof(Sample)>());
    else
        loop(component.step);
}

template <typename Sample>
void loadRow(const uint8_t* source, const Component& component, int32_t* row) {
    const int mask = (1 << component.depth) - 1;
    const int shift = component.shift;
    const int width = component.width;
    forStep<Sample>(component, [=](const auto step) {
        for (int x = 0; x < width; ++x)
            row[x] = (*reinterpret_cast<const Sample*>(source + (static_cast<ptrdiff_t>(x) * step)) >> shift) & mask;
    });
    std::fill(row - rowPadding, row, row[0]);
    std::fill(row + width, row + width + rowPadding, row[width - 1]);
}

template <typename Sample>
void storeRow(const int32_t* row, const Component& component, uint8_t* destination) {
    const int keptBits = ~(((1 << component.depth) - 1) << component.shift);
    const int shift = component.shift;
    const int width = component.width;
    forStep<Sample>(component, [=](const auto step) {
        for (int x = 0; x < width; ++x) {
            auto* const position = reinterpret_cast<Sample*>(destination + (static_cast<ptrdiff_t>(x) * step));
            *position = static_cast<Sample>((*position & keptBits) | (row[x] << shift));
        }
    });
}

// thresholds are in 8-bit, extraBits scales them to the depth of the sample
void rebuildRow(const int32_t* above, int32_t* woven, const int32_t* below, const int width, const int extraBits) {
    const IntVec weaveBelow = broadcast(4 << extraBits);
    const IntVec fullWeight = broadcast(8 << extraBits);
    for (int x = 0; x < width; x += lanes) {
        const IntVec sample = load(woven + x);
        const IntVec straightAbove = load(above + x);
        const IntVec straightBelow = load(below + x);
        const IntVec overshoot = max(sub(min(straightAbove, straightBelow), sample), sub(sample, max(straightAbove, straightBelow)));
        const IntVec weight = min(max(sub(overshoot, weaveBelow), broadcast(0)), fullWeight);
        if (allZero(weight))
            continue;
        IntVec bestCost = broadcast(INT_MAX);
        IntVec spatialSum = broadcast(0);
        for (int slant = -maxSlant; slant <= maxSlant; ++slant) {
            IntVec cost = broadcast((6 * std::abs(slant)) << extraBits);
            for (int tap = -1; tap <= 1; ++tap)
                cost = add(cost, abs(sub(load(above + x + slant + tap), load(below + x - slant + tap))));
            spatialSum = selectLess(cost, bestCost, add(load(above + x + slant), load(below + x - slant)), spatialSum);
            bestCost = min(bestCost, cost);
        }
        // sample + (spatialSum / 2 - sample) * weight / fullWeight, rounded to nearest
        const IntVec change = mul(sub(spatialSum, shiftLeft(sample, 1)), weight);
        store(woven + x, shiftRight(add(add(shiftLeft(sample, 4 + extraBits), change), fullWeight), 4 + extraBits));
    }
}

template <typename Sample>
void rebuildField(const uint8_t* source, const ptrdiff_t sourcePitch, uint8_t* destination, const ptrdiff_t destinationPitch, const Component& component, const int firstRow, int32_t* samples,
    const size_t rowSamples) {
    int32_t* above = samples + rowPadding;
    int32_t* below = above + rowSamples;
    int32_t* const woven = below + rowSamples;
    if (firstRow > 0)
        loadRow<Sample>(source, component, above);
    for (int y = firstRow; y < component.height; y += 2) {
        uint8_t* const output = destination + (y * destinationPitch);
        const bool hasAbove = y > 0;
        const bool hasBelow = y + 1 < component.height;
        if (hasBelow)
            loadRow<Sample>(source + ((y + 1) * sourcePitch), component, below);
        if (hasAbove && hasBelow) {
            loadRow<Sample>(source + (y * sourcePitch), component, woven);
            rebuildRow(above, woven, below, component.width, component.depth - 8);
            storeRow<Sample>(woven, component, output);
        } else if (hasAbove || hasBelow) {
            storeRow<Sample>(hasAbove ? above : below, component, output);
        }
        std::swap(above, below);
    }
}

bool supportedLayout(const AVPixelFormat format) {
    const auto* descriptor = av_pix_fmt_desc_get(format);
    constexpr uint64_t unsupported = AV_PIX_FMT_FLAG_BE | AV_PIX_FMT_FLAG_PAL | AV_PIX_FMT_FLAG_BITSTREAM | AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_BAYER | AV_PIX_FMT_FLAG_FLOAT;
    // UYYVYY411 has no constant distance between luma samples
    if (!descriptor || (descriptor->flags & unsupported) != 0 || format == AV_PIX_FMT_UYYVYY411)
        return false;
    return std::all_of(
        descriptor->comp, descriptor->comp + descriptor->nb_components, [](const AVComponentDescriptor& component) { return component.depth >= 8 && component.depth + component.shift <= 16; });
}
} // namespace

bool Deinterlacer::apply(AVFramePtr& frame) {
    const auto format = static_cast<AVPixelFormat>(frame->format);
    if (!supportedLayout(format))
        return false;
    const auto* descriptor = av_pix_fmt_desc_get(format);
    constexpr int alignment = 64;
    const int bytes = av_image_get_buffer_size(format, frame->width, frame->height, alignment);
    checkAv(bytes, "Invalid interlaced frame size");
    if (!pool || pooledBytes != bytes) {
        // vector code of the filters and encoders can read AFTER the last row!
        pool.reset(checkedAlloc(av_buffer_pool_init(static_cast<size_t>(bytes) + AV_INPUT_BUFFER_PADDING_SIZE, nullptr)));
        pooledBytes = bytes;
    }
    AVFramePtr progressive(checkedAlloc(av_frame_alloc()));
    progressive->buf[0] = checkedAlloc(av_buffer_pool_get(pool.get()));
    progressive->format = frame->format;
    progressive->width = frame->width;
    progressive->height = frame->height;
    checkAv(av_image_fill_arrays(progressive->data, progressive->linesize, progressive->buf[0]->data, format, frame->width, frame->height, alignment), "Lay out the deinterlaced frame");
    checkAv(av_frame_copy_props(progressive.get(), frame.get()), "Copy interlaced frame properties");
    checkAv(av_frame_copy(progressive.get(), frame.get()), "Copy interlaced frame");

    const size_t rowSamples = static_cast<size_t>(frame->width) + (2 * rowPadding) + lanes;
    samples.resize(3 * rowSamples);
    const int firstRow = rebuiltRowParity(fieldOrder(frame.get()));
    for (int index = 0; index < descriptor->nb_components; ++index) {
        const AVComponentDescriptor& layout = descriptor->comp[index];
        const bool chroma = index == 1 || index == 2;
        const Component component{layout.step, layout.shift, layout.depth, chroma ? AV_CEIL_RSHIFT(frame->width, descriptor->log2_chroma_w) : frame->width,
            chroma ? AV_CEIL_RSHIFT(frame->height, descriptor->log2_chroma_h) : frame->height};
        const auto rebuild = layout.depth + layout.shift > 8 ? rebuildField<uint16_t> : rebuildField<uint8_t>;
        rebuild(frame->data[layout.plane] + layout.offset, frame->linesize[layout.plane], progressive->data[layout.plane] + layout.offset, progressive->linesize[layout.plane], component, firstRow,
            samples.data(), rowSamples);
    }
    progressive->flags &= ~(AV_FRAME_FLAG_INTERLACED | AV_FRAME_FLAG_TOP_FIELD_FIRST);
    frame = std::move(progressive);
    return true;
}
} // namespace video_utils
