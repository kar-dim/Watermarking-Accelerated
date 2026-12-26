#include "AvUtil.hpp"
#include "common_utils.hpp"
#include "HostMemory.hpp"
#include "video_defines.hpp"
#include "video_utils.hpp"
#include "VideoPreviewParams.hpp"
#include "VideoProcessingContext.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <format>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

#if defined(_USE_CUDA_)
#include "cuda_utils.hpp"
#include "CudaArray.hpp"
#include "CudaCheck.hpp"
#include "CudaStreamManager.hpp"
#elif defined(_USE_OPENCL_)
#include "OclQueueManager.hpp"
#include "OclVideoInterop.hpp"
#include "opencl_utils.hpp"
#endif

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/packet.h>
#include "libavutil/avutil.h"
#include "libavutil/log.h"
#include <libavutil/hwcontext.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

/*!
 * \brief Video progress reporting and sampled CPU/GPU preview conversion
 * \author Dimitris Karatzas
 */
namespace WatermarkCore {
struct VideoPreview {
    std::chrono::steady_clock::time_point last{};
    bool disabled = false;
    int width = 0, height = 0;
    SwsContext* scaler = nullptr;
    std::unique_ptr<HostMemory<uint8_t>> host;
#if defined(_USE_CUDA_)
    CudaArray<uint8_t> pixels;
#elif defined(_USE_OPENCL_)
    cl::Buffer pixels;
    cl::Kernel kernel;
    std::unique_ptr<OclVideoFrame> source;
#endif
    ~VideoPreview() { sws_freeContext(scaler); }
};

VideoSession::VideoSession() = default;
VideoSession::~VideoSession() {
#if defined(_USE_OPENCL_)
    // after an error or cancellation the GPU can still use the frames and results of this session
    if (openclDevice)
        clFinish(openclDevice->getQueueRaw());
#endif
}
} // namespace WatermarkCore

namespace video_utils {
using namespace WatermarkCore;

void checkCancelled(const VideoSession* s) {
    if (s->settings.stopToken.stop_requested())
        throw VideoCancelled();
}

int interruptVideo(void* session) { return static_cast<VideoSession*>(session)->settings.stopToken.stop_requested() ? 1 : 0; }

struct LibavLogTarget {
    const VideoSession* session;
    VideoObserver* observer;
    size_t scopes = 0;
    std::recursive_mutex mutex;

    explicit LibavLogTarget(const VideoSession* session) : session(session), observer(session->settings.observer) {}

    void write(std::string text) {
        // libav messages can quote file content, terminals run its escape codes
        std::erase_if(text, [](const unsigned char c) { return (c < 0x20 && c != '\n' && c != '\t') || c == 0x7F; });
        const std::lock_guard lock(mutex);
        observer->onLog(text);
    }
};

namespace {
struct LibavLogRegistry {
    std::mutex mutex;
    std::unordered_map<const void*, std::weak_ptr<LibavLogTarget>> targets;
};

LibavLogRegistry& libavLogRegistry() {
    static LibavLogRegistry registry;
    return registry;
}

std::shared_ptr<LibavLogTarget> registeredLogTarget(const void* key) {
    auto& registry = libavLogRegistry();
    const std::lock_guard lock(registry.mutex);
    const auto found = registry.targets.find(key);
    return found == registry.targets.end() ? nullptr : found->second.lock();
}

struct LibavLogThreadState {
    int printPrefix = 1;
    std::string pending;
    std::weak_ptr<LibavLogTarget> owner;
};

thread_local std::shared_ptr<LibavLogTarget> activeLogTarget;
thread_local LibavLogThreadState libavLogState;

void flushLibavLog() noexcept {
    try {
        const auto owner = libavLogState.owner.lock();
        std::string pending = std::move(libavLogState.pending);
        libavLogState.pending.clear();
        libavLogState.printPrefix = 1;
        libavLogState.owner.reset();
        if (owner && !pending.empty())
            owner->write(pending + '\n');
    } catch (...) {}
}

std::shared_ptr<LibavLogTarget> contextLogTarget(const void* context) {
    for (int depth = 0; context && depth < 8; ++depth) {
        const auto* type = *static_cast<const AVClass* const*>(context);
        if (!type)
            break;
        if (type == avcodec_get_class()) {
            const auto* codec = static_cast<const AVCodecContext*>(context);
            if (auto target = registeredLogTarget(codec->opaque))
                return target;
        }
        if (!type->parent_log_context_offset)
            break;
        context = *reinterpret_cast<void* const*>(static_cast<const char*>(context) + type->parent_log_context_offset);
    }
    return activeLogTarget;
}

void forwardLibavLog(void* context, const int level, const char* format, va_list arguments) noexcept {
    try {
        if (level > av_log_get_level())
            return;
        const auto target = contextLogTarget(context);
        if (!target) {
            av_log_default_callback(context, level, format, arguments);
            return;
        }
        if (level > AV_LOG_WARNING)
            return;
        if (libavLogState.owner.lock() != target) {
            flushLibavLog();
            libavLogState.owner = target;
        }
        char piece[1024];
        int nextPrefix = libavLogState.printPrefix;
        va_list copiedArguments;
        va_copy(copiedArguments, arguments);
        const int messageSize = av_log_format_line2(context, level, format, copiedArguments, piece, sizeof(piece), &nextPrefix);
        va_end(copiedArguments);
        if (messageSize < 0 || messageSize == std::numeric_limits<int>::max())
            return;
        if (static_cast<size_t>(messageSize) >= sizeof(piece)) {
            std::string expanded(static_cast<size_t>(messageSize) + 1, '\0');
            av_log_format_line2(context, level, format, arguments, expanded.data(), static_cast<int>(expanded.size()), &libavLogState.printPrefix);
            libavLogState.pending.append(expanded.data(), static_cast<size_t>(messageSize));
        } else {
            libavLogState.printPrefix = nextPrefix;
            libavLogState.pending += piece;
        }
        const size_t lastNewline = libavLogState.pending.rfind('\n');
        if (lastNewline == std::string::npos)
            return;
        const std::string complete = libavLogState.pending.substr(0, lastNewline + 1);
        libavLogState.pending.erase(0, lastNewline + 1);
        target->write(complete);
    } catch (...) {
        // C++ exceptions must not unwind across FFmpeg C frames
    }
}

void installLibavLogCallback() {
    static std::once_flag once;
    std::call_once(once, [] {
        av_log_set_level(AV_LOG_INFO);
        av_log_set_callback(forwardLibavLog);
    });
}
} // namespace

LibavLogScope::LibavLogScope(const VideoSession* session) : previous(activeLogTarget) {
    installLibavLogCallback();
    if (session && session->settings.observer) {
        auto& registry = libavLogRegistry();
        const std::lock_guard lock(registry.mutex);
        auto& entry = registry.targets[session];
        target = entry.lock();
        if (!target) {
            target = std::make_shared<LibavLogTarget>(session);
            entry = target;
        }
        ++target->scopes;
    }
    flushLibavLog();
    activeLogTarget = target;
}

LibavLogScope::~LibavLogScope() {
    flushLibavLog();
    activeLogTarget = std::move(previous);
    if (target) {
        auto& registry = libavLogRegistry();
        const std::lock_guard lock(registry.mutex);
        if (--target->scopes == 0)
            registry.targets.erase(target->session);
    }
}

void attachLibavLog(AVCodecContext* context) {
    // frame-threaded codecs copy opaque into their worker contexts
    if (context && !context->opaque && activeLogTarget)
        context->opaque = const_cast<VideoSession*>(activeLogTarget->session);
}

void videoLog(const VideoSession* s, const std::string& text) {
    if (const auto target = registeredLogTarget(s))
        target->write(text);
    else if (s->settings.observer)
        s->settings.observer->onLog(text);
    else
        std::cout << CommonUtils::info(text);
}

void reportProgress(VideoSession* s, const VideoState state, const bool force, const AVFrame* frame) {
    if (!s->settings.observer)
        return;
    const auto now = std::chrono::steady_clock::now();
    auto& progress = s->progress;
    progress.state = state;
    // keep a timestamp origin for streams that do not report a start time
    if (frame && s->progressOrigin == AV_NOPTS_VALUE)
        s->progressOrigin = frame->best_effort_timestamp != AV_NOPTS_VALUE ? frame->best_effort_timestamp : frame->pts;
    if (!force && now - s->lastProgress < std::chrono::milliseconds(150))
        return;
    s->lastProgress = now;
    progress.elapsedSeconds = std::chrono::duration<double>(now - s->started).count();
    progress.fps = progress.elapsedSeconds > 0.0 ? progress.frames / progress.elapsedSeconds : 0.0;
    if (s->videoStream && s->inputDecoderCtx) {
        const auto* stream = s->videoStream;
        const auto* descriptor = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(stream->codecpar->format));
        progress.source = std::format("{} x {}  |  {}  |  {}{}", stream->codecpar->width, stream->codecpar->height, avcodec_get_name(stream->codecpar->codec_id),
            descriptor ? descriptor->name : "unknown format", isHDR(s) ? " HDR" : " SDR");
        if (descriptor)
            progress.source += std::format("  |  {}-bit", descriptor->comp[0].depth);
        const auto* transform = av_packet_side_data_get(stream->codecpar->coded_side_data, stream->codecpar->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
        if (transform && transform->size >= 9 * sizeof(int32_t)) {
            const auto* matrix = reinterpret_cast<const int32_t*>(transform->data);
            const double horizontal = std::hypot(static_cast<double>(matrix[0]), static_cast<double>(matrix[1]));
            const double vertical = std::hypot(static_cast<double>(matrix[3]), static_cast<double>(matrix[4]));
            if (horizontal > 0.0 && vertical > 0.0)
                progress.displayTransform = {matrix[0] / horizontal, matrix[1] / horizontal, matrix[3] / vertical, matrix[4] / vertical};
        }
        std::string decoder = "CPU";
        if (s->useHwDecoder) {
#if defined(_USE_CUDA_)
            decoder = "NVDEC";
#elif defined(_USE_OPENCL_)
            const AVBufferRef* device = s->inputDecoderCtx->hw_device_ctx;
            decoder = device && reinterpret_cast<const AVHWDeviceContext*>(device->data)->type == AV_HWDEVICE_TYPE_QSV ? "QSV" : "D3D11VA";
#endif
        }
        const std::string backend = getBackendName();
        progress.pipeline = "Decode: " + decoder + "  |  Process: " + (backend == "eigen" ? "Eigen (CPU)" : backend == "cuda" ? "CUDA" : "OpenCL");
        if (s->outputEncoderCtx)
            progress.pipeline += "  |  Encode: " + std::string(s->outputEncoderCtx->codec->name);
        const double timeBase = stream->time_base.num > 0 && stream->time_base.den > 0 ? av_q2d(stream->time_base) : 0.0;
        const double duration =
            stream->duration > 0 && timeBase > 0.0 ? stream->duration * timeBase : (s->inputFormatCtx->duration > 0 ? s->inputFormatCtx->duration / static_cast<double>(AV_TIME_BASE) : -1.0);
        if (duration > 0.0)
            progress.source += std::format("  |  {:.1f} s", duration);
        if (stream->nb_frames > 0)
            progress.fraction = progress.frames / static_cast<double>(stream->nb_frames);
        else if (frame && duration > 0.0 && timeBase > 0.0) {
            const int64_t pts = frame->best_effort_timestamp != AV_NOPTS_VALUE ? frame->best_effort_timestamp : frame->pts;
            if (pts != AV_NOPTS_VALUE) {
                const int64_t start = stream->start_time != AV_NOPTS_VALUE ? stream->start_time : s->progressOrigin != AV_NOPTS_VALUE ? s->progressOrigin : 0;
                progress.fraction = ((pts - start) * timeBase + std::max<int64_t>(0, frame->duration) * timeBase) / duration;
            }
        }
        if (progress.fraction >= 0.0)
            progress.fraction = std::clamp(progress.fraction, 0.0, 0.999);
        progress.remainingSeconds = progress.fraction > 0.0 ? progress.elapsedSeconds * (1.0 - progress.fraction) / progress.fraction : -1.0;
    }
    if (state == VideoState::Completed) {
        progress.fraction = 1.0;
        progress.remainingSeconds = 0.0;
    }
    s->settings.observer->onProgress(progress);
}

namespace {
#if defined(_USE_OPENCL_)
const char* previewKernel = R"CLC(
typedef struct {
    int width, height, outWidth, outHeight;
    int yPitch, uPitch, vPitch;
    int shiftX, shiftY, interleaved, gray;
    float yOffset, yScale, uvScale, redV, greenU, greenV, blueU;
} Params;
__kernel void preview(__global const uchar* src, int uOffset, int vOffset, __global uchar4* dst, Params p) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= p.outWidth || y >= p.outHeight) return;
    int sx = min(p.width - 1, (int)((x + 0.5f) * p.width / p.outWidth));
    int sy = min(p.height - 1, (int)((y + 0.5f) * p.height / p.outHeight));
    int cx = sx >> p.shiftX, cy = sy >> p.shiftY;
    float yy = (src[sy * p.yPitch + sx] - p.yOffset) * p.yScale;
    float u = p.gray ? 0.f : (src[uOffset + cy * p.uPitch + cx * (1 + p.interleaved)] - 128.f) * p.uvScale;
    float v = p.gray ? 0.f : (src[vOffset + cy * p.vPitch + cx * (1 + p.interleaved)] - 128.f) * p.uvScale;
    dst[y * p.outWidth + x] = (uchar4)(convert_uchar_sat_rte(yy + p.redV * v), convert_uchar_sat_rte(yy + p.greenU * u + p.greenV * v), convert_uchar_sat_rte(yy + p.blueU * u), 255);
}
)CLC";

cl::Program buildPreviewProgram() {
    auto& manager = OclQueueManager::getInstance();
    cl::Program program(manager.getContext(), previewKernel);
    program.build({manager.getDevice()});
    return program;
}
#endif

void renderPreview(VideoSession* s, const AVFrame* original, const bool encoded, VideoPreview& preview) {
    AVFramePtr mapped;
    const AVFrame* frame = original;
    AVPixelFormat format = static_cast<AVPixelFormat>(frame->format);
    const AVCodecContext* colors = encoded ? s->outputEncoderCtx.get() : s->inputDecoderCtx.get();
    const bool gpu = frame->hw_frames_ctx != nullptr;
    if (gpu)
        format = reinterpret_cast<const AVHWFramesContext*>(frame->hw_frames_ctx->data)->sw_format;
    VideoPreviewParams params{};
    params.width = frame->width;
    params.height = frame->height;
    int boxWidth = 960, boxHeight = 540;
    s->settings.observer->previewSize(boxWidth, boxHeight);
    boxWidth = std::clamp(boxWidth, 1, 1920);
    boxHeight = std::clamp(boxHeight, 1, 1080);
    AVRational aspect = s->videoStream->sample_aspect_ratio;
    if (aspect.num <= 0 || aspect.den <= 0)
        aspect = colors->sample_aspect_ratio;
    const double ratio = aspect.num > 0 && aspect.den > 0 ? av_q2d(aspect) : 1.0;
    const double scale = std::min({1.0, boxWidth / (params.width * ratio), boxHeight / static_cast<double>(params.height)});
    params.outWidth = std::max(1, static_cast<int>(std::lround(params.width * ratio * scale)));
    params.outHeight = std::max(1, static_cast<int>(std::lround(params.height * scale)));
    const size_t bytes = static_cast<size_t>(params.outWidth) * params.outHeight * 4;
    const bool resized = preview.width != params.outWidth || preview.height != params.outHeight;
    if (resized)
        preview.host = std::make_unique<HostMemory<uint8_t>>(bytes);
    // the first GPU frame can follow CPU frames of the same size
#if defined(_USE_CUDA_)
    if (gpu && (resized || preview.pixels.empty()))
        preview.pixels = CudaArray<uint8_t>(static_cast<int>(bytes), CudaStreamManager::getInstance().getComputeStream());
#elif defined(_USE_OPENCL_)
    if (gpu && (resized || !preview.pixels()))
        preview.pixels = cl::Buffer(OclQueueManager::getInstance().getContext(), CL_MEM_WRITE_ONLY, bytes);
#endif
    preview.width = params.outWidth;
    preview.height = params.outHeight;
    const auto* descriptor = av_pix_fmt_desc_get(format);
    if (!descriptor || descriptor->comp[0].depth != 8)
        throw std::runtime_error("Preview requires an 8-bit frame");
    params.shiftX = descriptor->log2_chroma_w;
    params.shiftY = descriptor->log2_chroma_h;
    params.gray = descriptor->nb_components < 3;
    params.interleaved = !params.gray && descriptor->comp[1].step == 2;
    params.yPitch = frame->linesize[0];
    params.uPitch = frame->linesize[1];
    params.vPitch = params.interleaved ? frame->linesize[1] : frame->linesize[2];
    const bool full = colors->color_range == AVCOL_RANGE_JPEG || format == AV_PIX_FMT_YUVJ420P || format == AV_PIX_FMT_YUVJ422P || format == AV_PIX_FMT_YUVJ444P;
    params.yOffset = full ? 0.0f : 16.0f;
    params.yScale = full ? 1.0f : 255.0f / 219.0f;
    params.uvScale = full ? 1.0f : 255.0f / 224.0f;
    // the stream has the real tag
    const AVColorSpace space = encoded ? colors->colorspace : s->videoStream->codecpar->color_space;
    const float kr = space == AVCOL_SPC_BT2020_NCL ? .2627f : space == AVCOL_SPC_BT709 ? .2126f : .299f;
    const float kb = space == AVCOL_SPC_BT2020_NCL ? .0593f : space == AVCOL_SPC_BT709 ? .0722f : .114f;
    params.redV = 2 * (1 - kr);
    params.blueU = 2 * (1 - kb);
    params.greenU = -kb * params.blueU / (1 - kr - kb);
    params.greenV = -kr * params.redV / (1 - kr - kb);
    if (!gpu) {
        preview.scaler = sws_getCachedContext(preview.scaler, frame->width, frame->height, format, params.outWidth, params.outHeight, AV_PIX_FMT_RGBA, SWS_BILINEAR, nullptr, nullptr, nullptr);
        if (!preview.scaler)
            throw std::runtime_error("Could not create preview converter");
        const int matrix = space == AVCOL_SPC_BT709 ? SWS_CS_ITU709 : space == AVCOL_SPC_BT2020_NCL ? SWS_CS_BT2020 : SWS_CS_ITU601;
        const int* coefficients = sws_getCoefficients(matrix);
        checkAv(sws_setColorspaceDetails(preview.scaler, coefficients, full, coefficients, 1, 0, 1 << 16, 1 << 16), "Preview color conversion");
        uint8_t* planes[]{preview.host->get(), nullptr, nullptr, nullptr};
        const int pitches[]{params.outWidth * 4, 0, 0, 0};
        checkAv(sws_scale(preview.scaler, frame->data, frame->linesize, 0, frame->height, planes, pitches), "Preview scaling");
    } else {
#if defined(_USE_CUDA_)
        const auto stream = CudaStreamManager::getInstance().getComputeStream();
        // read back only thumbnail pixels, full-size frames stay on the GPU
        cuda_utils::launchVideoPreview(frame->data[0], frame->data[1], params.interleaved ? frame->data[1] + 1 : frame->data[2], preview.pixels.data(), params, stream);
        CUDA_CHECK(cudaMemcpyAsync(preview.host->get(), preview.pixels.data(), bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
#elif defined(_USE_OPENCL_)
        auto& manager = OclQueueManager::getInstance();
        // encoder copies can still be pending when the preview reads the frame
        if (encoded && s->openclVideoOutput)
            s->openclVideoOutput->waitForPreview(frame);
        if (frame->format == AV_PIX_FMT_QSV) {
            mapped.reset(av_frame_alloc());
            if (!mapped)
                throw std::bad_alloc();
            mapped->format = AV_PIX_FMT_D3D11;
            checkAv(av_hwframe_map(mapped.get(), frame, AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_DIRECT), "Map preview surface");
            frame = mapped.get();
        }
        if (!preview.source)
            preview.source = manager.getVideoInterop()->createFrame(frame, manager.getQueueRaw());
        preview.source->stage(frame);
        const auto& packed = preview.source->copyFrom(frame);
        const auto* planar = av_pix_fmt_desc_get(preview.source->planarFormat());
        params.shiftX = planar->log2_chroma_w;
        params.shiftY = planar->log2_chroma_h;
        params.interleaved = 0;
        params.yPitch = frame->width;
        params.uPitch = params.vPitch = AV_CEIL_RSHIFT(frame->width, params.shiftX);
        const int uOffset = frame->width * frame->height;
        const int vOffset = uOffset + params.uPitch * AV_CEIL_RSHIFT(frame->height, params.shiftY);
        if (!preview.kernel()) {
            preview.kernel = cl::Kernel(cl_utils::DeviceProgramCache<buildPreviewProgram>::getProgram(), "preview");
        }
        preview.kernel.setArg(0, packed);
        preview.kernel.setArg(1, uOffset);
        preview.kernel.setArg(2, vOffset);
        preview.kernel.setArg(3, preview.pixels);
        preview.kernel.setArg(4, params);
        manager.getQueue().enqueueNDRangeKernel(preview.kernel, cl::NullRange, cl::NDRange(params.outWidth, params.outHeight));
        manager.getQueue().enqueueReadBuffer(preview.pixels, CL_TRUE, 0, bytes, preview.host->get());
#else
        throw std::runtime_error("GPU preview unavailable in the CPU build");
#endif
    }
    s->settings.observer->onPreview(preview.host->get(), params.outWidth, params.outHeight, params.outWidth * 4);
}
} // namespace

bool previewDue(const VideoSession* s) {
    if (!s->settings.observer || !s->settings.observer->wantsPreview())
        return false;
    return !s->preview || (!s->preview->disabled && std::chrono::steady_clock::now() - s->preview->last >= std::chrono::milliseconds(33));
}

void previewVideoFrame(VideoSession* s, const AVFrame* frame, const bool encoded) {
    if (!previewDue(s))
        return;
    if (!s->preview)
        s->preview = std::make_unique<VideoPreview>();
    auto& preview = *s->preview;
    preview.last = std::chrono::steady_clock::now();
    try {
        renderPreview(s, frame, encoded, preview);
    } catch (const std::exception& error) {
        // a preview failure must not discard an otherwise valid output
        preview.disabled = true;
        videoLog(s, std::string("Preview disabled: ") + error.what() + "\n");
    }
}
} // namespace video_utils
