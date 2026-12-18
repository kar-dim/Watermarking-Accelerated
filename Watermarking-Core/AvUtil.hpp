#pragma once

/*!
 *  \brief  libav error reporting, frame timestamp helpers, and utility functions
 *  \author Dimitris Karatzas
 */

#include "video_defines.hpp"
#include "include/Utf8Path.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

extern "C" {
#include "libavcodec/avcodec.h"
#include "libavcodec/codec.h"
#include "libavcodec/packet.h"
#include "libavutil/avstring.h"
#include "libavutil/avutil.h"
#include "libavutil/dict.h"
#include "libavutil/error.h"
#include "libavutil/frame.h"
#include "libavutil/mathematics.h"
#include "libavutil/pixfmt.h"
#include "libavutil/rational.h"
}

namespace video_utils {

template <typename T>
T* checkedAlloc(T* allocated) {
    if (allocated == nullptr)
        throw std::bad_alloc();
    return allocated;
}

// deterministic input or option failure that will fail identically on every GPU
struct NonRetryableMediaError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline void checkMediaError(const bool condition, const std::string& message) {
    if (condition)
        throw NonRetryableMediaError(message);
}

using MediaLog = std::function<void(const std::string&)>;

inline std::string avErrorText(const int avRet) {
    char buf[AV_ERROR_MAX_STRING_SIZE] = {0};
    av_strerror(avRet, buf, sizeof(buf));
    return buf;
}

inline void checkAv(const int avRet, const std::string& what) {
    if (avRet < 0)
        throw std::runtime_error(what + ": " + avErrorText(avRet));
}

inline void dropReencodedStreamTags(AVDictionary** metadata) {
    constexpr std::array<std::string_view, 8> staleTags{
        "BPS", "DURATION", "NUMBER_OF_FRAMES", "NUMBER_OF_BYTES", "_STATISTICS_WRITING_APP", "_STATISTICS_WRITING_DATE_UTC", "_STATISTICS_TAGS", "ENCODER"};
    std::vector<std::string> staleKeys;
    const AVDictionaryEntry* entry = nullptr;
    while ((entry = av_dict_iterate(*metadata, entry)) != nullptr) {
        const std::string_view key = entry->key;
        const bool stale = std::ranges::any_of(staleTags, [key](const std::string_view name) {
            // Matroska also exposes language tags as NAME-language
            return key.size() >= name.size() && av_strncasecmp(key.data(), name.data(), name.size()) == 0 && (key.size() == name.size() || key[name.size()] == '-');
        });
        if (stale)
            staleKeys.emplace_back(key);
    }
    // dictionary edits invalidate the iterator
    for (const std::string& key : staleKeys)
        av_dict_set(metadata, key.c_str(), nullptr, AV_DICT_MATCH_CASE);
}

inline int64_t framePts(const AVFrame* f) { return (f->pts != AV_NOPTS_VALUE) ? f->pts : f->best_effort_timestamp; }

struct FrameTiming {
    int64_t pts = 0;
    int64_t duration = 0;
};

// one frame at nominal frame rate in stream time base, 0 when undeclared
inline int64_t nominalFrameDuration(const AVRational frameRate, const AVRational timeBase) {
    if (frameRate.num <= 0 || frameRate.den <= 0)
        return 0;
    return av_rescale_q(1, av_inv_q(frameRate), timeBase);
}

inline bool enforceMonotonicDts(AVPacket* packet, int64_t& lastWrittenDts) {
    if (packet->dts == AV_NOPTS_VALUE)
        return false;
    bool repaired = false;
    if (packet->pts != AV_NOPTS_VALUE && packet->dts > packet->pts) {
        packet->dts = packet->pts;
        repaired = true;
    }
    if (lastWrittenDts != AV_NOPTS_VALUE && packet->dts <= lastWrittenDts) {
        if (lastWrittenDts == std::numeric_limits<int64_t>::max())
            throw std::runtime_error("Encoded video DTS exceeds the supported timestamp range");
        const int64_t earliest = lastWrittenDts + 1;
        if (packet->pts != AV_NOPTS_VALUE && packet->pts < earliest)
            packet->pts = earliest;
        packet->dts = earliest;
        repaired = true;
    }
    lastWrittenDts = packet->dts;
    return repaired;
}

// libavcodec does not always carry frame duration into packet, keyed by pts for reordered packets
class PacketDurations {
  public:
    void remember(const AVFrame* frame) {
        if (frame->pts != AV_NOPTS_VALUE && frame->duration > 0)
            byPts_.insert_or_assign(frame->pts, frame->duration);
        if (byPts_.size() > 4096)
            byPts_.erase(byPts_.begin());
    }
    // caller duration wins over encoder B-frame interval
    void restore(AVPacket* packet) {
        const auto found = byPts_.find(packet->pts);
        if (found == byPts_.end())
            return;
        packet->duration = found->second;
        byPts_.erase(found);
    }

  private:
    std::map<int64_t, int64_t> byPts_;
};

class OptionDict {
  public:
    explicit OptionDict(AVDictionary* dict = nullptr) noexcept : m_dict(dict) {}
    ~OptionDict() { av_dict_free(&m_dict); }
    OptionDict(const OptionDict&) = delete;
    OptionDict& operator=(const OptionDict&) = delete;
    OptionDict(OptionDict&& other) noexcept : m_dict(other.m_dict) { other.m_dict = nullptr; }
    OptionDict& operator=(OptionDict&& other) noexcept {
        if (this != &other) {
            av_dict_free(&m_dict);
            m_dict = other.m_dict;
            other.m_dict = nullptr;
        }
        return *this;
    }
    AVDictionary** ptr() noexcept { return &m_dict; }
    const AVDictionary* get() const noexcept { return m_dict; }
    AVDictionary* release() noexcept {
        AVDictionary* d = m_dict;
        m_dict = nullptr;
        return d;
    }

  private:
    AVDictionary* m_dict = nullptr;
};

using WatermarkCore::pathFromUtf8;

// checks if both paths point to same physical file
inline bool sameFileOnDisk(const std::filesystem::path& left, const std::filesystem::path& right) {
    std::error_code error;
    return std::filesystem::equivalent(left, right, error) && !error;
}

inline bool encoderSupportsPixFmt(const AVCodec* encoder, const AVPixelFormat want) {
    const void* configs = nullptr;
    int count = 0;
    if (avcodec_get_supported_config(nullptr, encoder, AV_CODEC_CONFIG_PIX_FORMAT, 0, &configs, &count) < 0 || !configs)
        return true;
    const auto* formats = static_cast<const AVPixelFormat*>(configs);
    return std::find(formats, formats + count, want) != formats + count;
}

} // namespace video_utils
