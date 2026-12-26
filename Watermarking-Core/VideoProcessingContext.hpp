#pragma once

#include "AuxiliaryMux.hpp"
#include "AvUtil.hpp"
#include "buffer.hpp"
#include "Deinterlace.hpp"
#include "include/WatermarkCore.hpp"
#include "OutputFile.hpp"
#include "video_defines.hpp"
#include "VideoObserver.hpp"
#include "WatermarkBase.hpp"
#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <type_traits>
#include <utility>

#if defined(_USE_OPENCL_)
#include "OclHdrTonemap.hpp"
#include "OclQueueManager.hpp"
#include "OclVideoInterop.hpp"
#endif

extern "C" {
#include "libavformat/avformat.h"
#include "libavfilter/avfilter.h"
#include "libavutil/avutil.h"
#include "libavutil/pixfmt.h"
#include "libavutil/rational.h"
}

namespace WatermarkCore {
struct VideoPreview;
/*!
 *  \brief  The unified internal session for video processing,
 *          this is hidden from the public API but shared internally
 *  \author Dimitris Karatzas
 */
struct VideoSession {
    VideoSession();
    ~VideoSession();
    VideoSettings settings{};
    VideoProgress progress;
    std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point lastProgress{};
    int64_t progressOrigin = AV_NOPTS_VALUE;
    std::unique_ptr<VideoPreview> preview;
#if defined(_USE_CUDA_)
    // page-locked frames of the CPU decoder, declared before it because its threads allocate until it closes
    std::mutex decoderFramesMutex;
    video_utils::AVBufferPoolPtr decoderFrames;
    size_t decoderFrameBytes = 0;
#endif
    video_utils::AVFormatContextPtr inputFormatCtx;
    video_utils::AVCodecContextPtr inputDecoderCtx;
    const AVStream* videoStream = nullptr;
    int videoStreamIndex = -1;
    bool useHwDecoder = false;
    // decoded frames held before processing, decoder surfaces must cover them
    size_t decodeLookahead = 0;
#if defined(_USE_OPENCL_)
    std::shared_ptr<OclQueueManager> openclDevice;
    // QSV direct mappings retain source frame without D3D11 frames descriptor
    video_utils::AVBufferRefPtr openclMappedFrames;
    std::unique_ptr<OclVideoFrame> openclVideoFrame;
    std::unique_ptr<OclHdrTonemap> openclHdrTonemap;
    std::unique_ptr<OclVideoOutput> openclVideoOutput;
#endif
    int deviceIndex = -1;
    // software format every decoded frame must have
    AVPixelFormat decodedFormat = AV_PIX_FMT_NONE;
    // 8-bit planar YUV format of encoded frames, none in detection
    AVPixelFormat outputFormat = AV_PIX_FMT_NONE;
    // guessed stream frame rate used when frame has no duration
    AVRational frameRate{0, 1};
    int64_t nominalFrameDuration = 0;
    // pts for next frame without timestamp
    int64_t nextFramePts = 0;
    // HDR input tonemapped to SDR
    bool isHdr = false;
    // interlaced frames of the CPU decoders, NVDEC deinterlaces its own
    video_utils::Deinterlacer deinterlacer;
    bool reportedInterlacing = false;
    std::unique_ptr<WatermarkBase> watermarkObj;
    // reused software encoder frame buffers, pinned on GPU builds for direct readback
    video_utils::AVBufferPoolPtr encoderFramePool;
    // optional filter graph for 10-bit conversion and tonemapping
    video_utils::AVFilterGraphPtr filterGraph;
    AVFilterContext* buffersrcCtx = nullptr;
    AVFilterContext* buffersinkCtx = nullptr;
    // frame processing buffers reused per frame
    ImageBuffer inputFrame;
    ImageOutputBuffer watermarkedFrame;
#if defined(_USE_CUDA_)
    struct EventDeleter {
        void operator()(const cudaEvent_t event) const { cudaEventDestroy(event); }
    };
    std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventDeleter> frameFinished;
    CudaArray<uint8_t> hostYScratch;
    CudaArray<uint8_t> chromaScratch;
    CudaArray<uint8_t> hdrUvScratch;
    CudaArray<uint8_t> hdrYScratch;
    CudaArray<uint16_t> hdrPlanarScratch;
#elif defined(_USE_OPENCL_)
    OclArray<uint8_t> hostYScratch;
    OclArray<uint8_t> progressivePlanes;
    // CPU-decoded frames that the GPU may still read, oldest first
    struct UploadedFrame {
        video_utils::AVFramePtr frame;
        cl::Event read;
    };
    std::deque<UploadedFrame> uploadedFrames;
    // detections that the GPU may still run, oldest first
    struct PendingDetection {
        int64_t pts = AV_NOPTS_VALUE;
        int index = 0;
        float correlation = 0.0f;
        cl::Event ready;
    };
    std::deque<PendingDetection> pendingDetections;
#endif
    // output encoding in embed mode
    OutputFile outputFile; // destroyed after FFmpeg contexts close handles
    video_utils::AVOutputFormatContextPtr outputFormatCtx;
    video_utils::AVCodecContextPtr outputEncoderCtx;
    video_utils::AuxiliaryMux auxMux; // audio remux and subtitle transcode
    int outputVideoStreamIndex = -1;
    video_utils::PacketDurations frameDurations;
    // only for QSV encoders
    std::optional<video_utils::PresentationOrderDts> presentationOrderDts;
    int64_t lastWrittenVideoDts = AV_NOPTS_VALUE;
    bool reportedDtsRepair = false;
    // newest encoded packet is held back to stretch last packet in decode order to presentation end
    video_utils::AVPacketPtr heldPacket;
    video_utils::AVPacketPtr encodePacket;
    bool holdingPacket = false;
    bool stretchLastPacket = false;
    int64_t presentationEnd = AV_NOPTS_VALUE;
    int64_t firstReorderDelay = 0;
    uint64_t encodedPackets = 0;
    std::pair<int, int> dimensions{};
    inline std::pair<int, int> videoDims() const { return dimensions; }
};

} // namespace WatermarkCore
