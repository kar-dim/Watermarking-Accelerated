#pragma once
#include "OclQueueManager.hpp"
#include "opencl_init.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

/*!
 *  \brief  Utility functions for OpenCL operations
 *  \author Dimitris Karatzas
 */
namespace cl_utils {
class KernelBuilder {
  private:
    cl::Kernel kernel;
    int argsCounter;

  public:
    KernelBuilder(const cl::Program& program, const char* name);

    /*! \brief setArg overload taking a POD type */
    template <typename... T>
    KernelBuilder& args(const T&... values) {
        (kernel.setArg<T>(argsCounter++, values), ...);
        return *this;
    }

    /*! \brief Build the cl::Kernel object */
    cl::Kernel build() const;
};

// sets all arguments of a (cached) kernel in order
template <typename... T>
void setArgs(cl::Kernel& kernel, const T&... values) {
    cl_uint index = 0;
    (kernel.setArg(index++, values), ...);
}

// helper method to build watermark opencl kernels from source (WINDOW_SIZE=p), workgroup size (WG_SIZE) is probed: the largest power of
// 2 <= 256 the device supports for which every kernel of the program fits (register / local memory limits), halved to 64
cl::Program buildKernels(const int p);

// probed workgroup size
int workGroupSize(const cl::Program& program);
size_t shiftScratchBytes(const cl::Program& program, int p, int groupSize);

// tile patches per work-item of the detection kernel (DT_OWN). 3 need more than 32 KB of local memory at p >= 7 with 256 work-items,
// which halves the work-groups on GPUs with 64 KB per CU
inline constexpr int detectionTilePatches = 2;

// selected native half storage conversion, false when the integer fallback is used
bool usesNativeHalfStorage(const cl::Program& program);

// helper method to build utility opencl kernels from source (no WINDOW_SIZE dependency)
cl::Program buildUtilityKernels();

// builds the watermark generation kernels (exact arithmetic: not in the utility program, it is built with unsafe math)
cl::Program buildGenerationKernels();

// WATERMARK_OPENCL_FORCE_PORTABLE_REDUCTIONS=1 disables optimized reductions
bool forcePortableReductionsRequested();

enum class ReductionMode { Portable, WorkGroupCollective, Subgroup };

// inspect the selected reduction implementation in a built watermark program
ReductionMode reductionMode(const cl::Program& program);

// context keys keep programs from different GPUs apart
template <int p>
struct OpenCLKernelCache {
    static cl::Program getProgram() {
        static std::unordered_map<uint64_t, cl::Program> programs;
        static std::mutex mutex;
        std::lock_guard lock(mutex);
        auto& mgr = OclQueueManager::getInstance();

        const uint64_t cacheKey = (mgr.getContextGeneration() << 1) | static_cast<uint64_t>(forcePortableReductionsRequested());
        if (programs.find(cacheKey) == programs.end())
            programs[cacheKey] = buildKernels(p);
        return programs[cacheKey];
    }
};

// cache for a program that does not depend on p (utility kernels, watermark generation), one per device
template <cl::Program (*build)()>
struct DeviceProgramCache {
    static cl::Program getProgram() {
        static std::unordered_map<uint64_t, cl::Program> programs;
        static std::mutex mutex;
        std::lock_guard lock(mutex);
        auto& mgr = OclQueueManager::getInstance();

        const uint64_t key = mgr.getContextGeneration();
        if (programs.find(key) == programs.end())
            programs[key] = build();
        return programs[key];
    }
};
// builds and caches the watermark kernels of p for the selected device
void prepareWatermarkKernels(int p);

using UtilityKernelCache = DeviceProgramCache<buildUtilityKernels>;
using GenerationKernelCache = DeviceProgramCache<buildGenerationKernels>;

// watermark generation (ChaCha20 + Box-Muller): "numElements" half values from the ChaCha20 start state
void launchGenerateWatermarkKernel(const std::array<uint32_t, 16>& baseState, const cl::Buffer& watermark, const int64_t numElements, cl::CommandQueue& queue);

// test only kernel: the Box-Muller transform of the generation kernel on (x1, x2) pairs of 24-bit random values, writes (z0, z1) pairs
void launchBoxMullerKernel(const cl::Buffer& randomPairs, const cl::Buffer& normals, const int pairs, cl::CommandQueue& queue);

// calculate the maximum power of two work group size for a device
unsigned int maxPow2WorkGroupSize(const cl::Device& device);

// local-memory bytes needed by a reduction kernel for the requested launch shape
// (one slot per subgroup on the optimized path, one per work-item on the fallback)
std::size_t reductionScratchBytes(const cl::Program& program, const char* kernelName, const cl::NDRange& localRange, std::size_t valuesPerReduction);

// row-major planar uchar image (1 or 3 channels) -> the displayed (EXIF oriented) column-major planar uchar RGB + column-major float luma, and the optional display copy
void launchOrientRowMajorToColMajor(const cl::Buffer& src, const cl::Buffer& rgbDst, const cl::Buffer& grayDst, const cl::Buffer& display, const int srcWidth, const int srcHeight, const int channels,
    const int orientation, cl::CommandQueue& queue);

// uint8 col-major to float col-major grayscale on GPU, with optional RGB weighting
void launchU8ToFloatGray(const cl::Buffer& input, const cl::Buffer& output, const int planeSize, const int numChannels, cl::CommandQueue& queue);

// coalesced tiled transpose: column-major uchar -> row-major uchar on GPU, multichannel via z-dimension
void launchColMajorToRowMajorU8(const cl::Buffer& src, const cl::Buffer& dst, const int width, const int height, const int channels, cl::CommandQueue& queue);

// coalesced tiled transpose: column-major planar uchar -> row-major interleaved uchar (RGBRGB..., the display layout) on GPU
void launchColMajorToInterleavedU8(const cl::Buffer& src, const cl::Buffer& dst, const int width, const int height, const int channels, cl::CommandQueue& queue);

// coalesced tiled transpose: row-major uchar (with pitch) -> column-major float on GPU (port of CUDA pitchedToFloat kernel)
void launchPitchedToFloat(const cl::Buffer& src, const cl::Buffer& dst, const int width, const int height, const int pitch, cl::CommandQueue& queue);

// deinterlaces one packed 8-bit plane that starts at "offset" of both buffers, rows with "rebuiltParity" belong to the second field
void launchDeinterlacePlane(const cl::Buffer& src, const cl::Buffer& dst, size_t offset, int width, int height, int rebuiltParity, cl::CommandQueue& queue);

// helper method to calculate the number of local groups needed for a specific number of elements and local size, with a maximum of 2560 blocks (used for grid-stride kernels only)
inline int calculateLocalGroupsNumber(const int N, const int localSize) { return std::min((N + localSize - 1) / localSize, 2560); }

// rounds n up to the nearest multiple of blockSize (used to compute global NDRange sizes for 2D tiled kernels)
inline int roundUp(const int n, const int blockSize) { return ((n + blockSize - 1) / blockSize) * blockSize; }

// helper method to execute an OpenCL kernel and throw detailed error on failure
template <typename Func>
auto executeKernel(const Func& kernelFunc, const std::string& context) {
    try {
        return kernelFunc();
    } catch (const cl::Error& ex) { throw DriverError(ex.err(), std::string(ex.what()) + " in " + context); }
}
} // namespace cl_utils
