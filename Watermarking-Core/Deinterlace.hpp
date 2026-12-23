#pragma once

#include "libavutil/frame.h"
#include "video_defines.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

/*!
 *  \brief  Motion adaptive deinterlacing of decoded frames
 *  \author Dimitris Karatzas
 */
namespace video_utils {
enum class FieldOrder { Progressive, TopFirst, BottomFirst };

// only the flag of each frame, the field order of the container is not reliable at all
inline FieldOrder fieldOrder(const AVFrame* frame) {
    if ((frame->flags & AV_FRAME_FLAG_INTERLACED) == 0)
        return FieldOrder::Progressive;
    return (frame->flags & AV_FRAME_FLAG_TOP_FIELD_FIRST) != 0 ? FieldOrder::TopFirst : FieldOrder::BottomFirst;
}

constexpr int rebuiltRowParity(const FieldOrder order) { return order == FieldOrder::TopFirst ? 1 : 0; }

class Deinterlacer {
  public:
    bool apply(AVFramePtr& frame);

  private:
    AVBufferPoolPtr pool;
    int pooledBytes = 0;
    std::vector<int32_t> samples;
};
} // namespace video_utils
