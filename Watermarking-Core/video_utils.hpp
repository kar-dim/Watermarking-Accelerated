#pragma once

#include "video_defines.hpp"
#include "VideoProcessingContext.hpp"
#include <memory>
#include <string>

extern "C" {
#include "libavcodec/avcodec.h"
#include "libavcodec/codec_par.h"
#include "libavformat/avformat.h"
#include "libavformat/avio.h"
#include "libavutil/pixdesc.h"
#include "libavutil/pixfmt.h"
}

/*!
 *  \brief  Video decoding, watermark processing and encoding utilities
 *  \author Dimitris Karatzas
 */
namespace video_utils {
// rejects formats whose components exceed 8 bits
inline bool is10bit(const AVCodecContext* codecCtx, const AVStream* st, AVPixelFormat decoded = AV_PIX_FMT_NONE) {
    const auto exceeds8Bits = [](const AVPixelFormat format) {
        if (format == AV_PIX_FMT_NONE)
            return false;
        const AVPixFmtDescriptor* descriptor = av_pix_fmt_desc_get(format);
        return descriptor && descriptor->nb_components > 0 && descriptor->comp[0].depth > 8;
    };
    return exceeds8Bits(decoded) || exceeds8Bits(codecCtx->pix_fmt) || exceeds8Bits(codecCtx->sw_pix_fmt) || exceeds8Bits(static_cast<AVPixelFormat>(st->codecpar->format)) ||
           st->codecpar->bits_per_raw_sample > 8;
}
// PQ HDR10 or HLG HDR
inline bool isHDR(const AVColorTransferCharacteristic transfer) { return transfer == AVCOL_TRC_SMPTE2084 || transfer == AVCOL_TRC_ARIB_STD_B67; }
// the stream parameters decide, cuvid overwrites the color fields of its context when it decodes
inline bool isHDR(const WatermarkCore::VideoSession* s) { return s->isHdr || isHDR(s->videoStream->codecpar->color_trc); }

enum class VideoMode { EMBED, DETECT };

AVCodecContextPtr openDecoder(WatermarkCore::VideoSession* session);
// opens one local file, returns a libav status and throws if the file links to other files
int openMediaFile(AVFormatContextPtr& input, const std::string& path, const AVIOInterruptCB& interrupt);
int findVideoStream(const AVFormatContext* inputFormatCtx);
bool initFilterGraph(WatermarkCore::VideoSession* s);
int videoDispatcher(WatermarkCore::VideoSession* s, VideoMode op, bool needsFilter = false);
void initOutputEncoder(WatermarkCore::VideoSession* s);
void flushAndFinalize(WatermarkCore::VideoSession* s, bool replaceExistingOutput = true);
// failed embed closes and deletes temporary output file
void discardOutput(WatermarkCore::VideoSession* s) noexcept;
void checkCancelled(const WatermarkCore::VideoSession* s);
int interruptVideo(void* session);
void reportProgress(WatermarkCore::VideoSession* s, WatermarkCore::VideoState state, bool force = true, const AVFrame* frame = nullptr);
bool previewDue(const WatermarkCore::VideoSession* s);
void previewVideoFrame(WatermarkCore::VideoSession* s, const AVFrame* frame, bool encoded);
void videoLog(const WatermarkCore::VideoSession* s, const std::string& text);

void attachLibavLog(AVCodecContext* context);
struct LibavLogTarget;

// codec workers use their context tag when they have no thread-local scope
class LibavLogScope {
  public:
    explicit LibavLogScope(const WatermarkCore::VideoSession* session);
    ~LibavLogScope();
    LibavLogScope(const LibavLogScope&) = delete;
    LibavLogScope& operator=(const LibavLogScope&) = delete;

  private:
    std::shared_ptr<LibavLogTarget> previous;
    std::shared_ptr<LibavLogTarget> target;
};
} // namespace video_utils
