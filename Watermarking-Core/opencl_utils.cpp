#include "common_utils.hpp"
#include "kernels/generation_kernels.hpp"
#include "kernels/half_kernels.hpp"
#include "kernels/kernels.hpp"
#include "kernels/utility_kernels.hpp"
#include "MeShiftLayout.hpp"
#include "OclQueueManager.hpp"
#include "opencl_utils.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using std::cout;
using std::string;

/*!
 *  \brief  OpenCL runtime initialization, kernel caching, device query, and execution dispatch
 *  \author Dimitris Karatzas
 */

namespace {
bool hasExtension(const string& extensions, const std::string_view wanted) {
    std::istringstream list(extensions);
    string extension;
    while (list >> extension) {
        if (extension == wanted)
            return true;
    }
    return false;
}

bool hasOpenCLCFeature(const cl::Device& device, const std::string_view wanted) {
    try {
        for (const auto& feature : device.getInfo<CL_DEVICE_OPENCL_C_FEATURES>()) {
            if (std::string_view(feature.name, std::strlen(feature.name)) == wanted)
                return true;
        }
    } catch (const cl::Error&) {}
    return false;
}

string openClStdOption(const cl::Device& device) {
    const string reported = device.getInfo<CL_DEVICE_OPENCL_C_VERSION>();
    if (reported.find("OpenCL C 3.") != string::npos)
        return "-cl-std=CL3.0";
    if (reported.find("OpenCL C 2.") != string::npos)
        return "-cl-std=CL2.0";
    if (reported.find("OpenCL C 1.1") != string::npos)
        return "-cl-std=CL1.1";
    return "-cl-std=CL1.2";
}

string latestOpenClStdOption(const cl::Device& device) {
    // query language versions rather than inferring from device API version
    try {
        cl_version newest = 0;
        for (const auto& version : device.getInfo<CL_DEVICE_OPENCL_C_ALL_VERSIONS>()) {
            if (std::string_view(version.name) == "OpenCL C")
                newest = std::max(newest, version.version);
        }
        if (newest >= CL_MAKE_VERSION(3, 0, 0))
            return "-cl-std=CL3.0";
        if (newest >= CL_MAKE_VERSION(2, 0, 0))
            return "-cl-std=CL2.0";
    } catch (const cl::Error&) {}
    return openClStdOption(device);
}

enum class SubgroupDialect { None, Core, Khronos, Intel };

SubgroupDialect subgroupDialect(const cl::Device& device) {
    const string extensions = device.getInfo<CL_DEVICE_EXTENSIONS>();
    if (hasExtension(extensions, "cl_intel_subgroups"))
        return SubgroupDialect::Intel;
    if (hasExtension(extensions, "cl_khr_subgroups"))
        return SubgroupDialect::Khronos;
    if (hasOpenCLCFeature(device, "__opencl_c_subgroups"))
        return SubgroupDialect::Core;
    return SubgroupDialect::None;
}

bool supportsWorkGroupCollectives(const cl::Device& device) {
    const string standard = latestOpenClStdOption(device);
    if (standard == "-cl-std=CL2.0")
        return true;
    return standard == "-cl-std=CL3.0" && hasOpenCLCFeature(device, "__opencl_c_work_group_collective_functions");
}

string subgroupBuildDefine(const SubgroupDialect dialect) {
    if (dialect == SubgroupDialect::Intel)
        return " -DWM_SUBGROUP_REDUCTIONS=1 -DWM_INTEL_SUBGROUPS=1";
    if (dialect == SubgroupDialect::Khronos)
        return " -DWM_SUBGROUP_REDUCTIONS=1 -DWM_KHR_SUBGROUPS=1";
    if (dialect == SubgroupDialect::Core)
        return " -DWM_SUBGROUP_REDUCTIONS=1";
    return {};
}

const char* subgroupDescription(const SubgroupDialect dialect) {
    if (dialect == SubgroupDialect::Intel)
        return "cl_intel_subgroups";
    if (dialect == SubgroupDialect::Khronos)
        return "cl_khr_subgroups";
    if (dialect == SubgroupDialect::Core)
        return "core OpenCL C subgroups";
    return "portable local-memory reductions";
}

bool tryBuildProgram(cl::Program& program, const cl::Device& device, const string& options, string& buildLog) {
    try {
        program.build(device, options.c_str());
        return true;
    } catch (const cl::Error& error) {
        if (error.err() != CL_BUILD_PROGRAM_FAILURE && error.err() != CL_INVALID_BUILD_OPTIONS)
            throw;
        try {
            if (program.get() != nullptr)
                buildLog = program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device);
        } catch (const cl::Error&) {}
        return false;
    }
}
} // namespace

namespace cl_utils {
KernelBuilder::KernelBuilder(const cl::Program& program, const char* name) : kernel(program, name), argsCounter(0) {}

cl::Kernel KernelBuilder::build() const { return kernel; }

bool forcePortableReductionsRequested() {
    const char* value = std::getenv("WATERMARK_OPENCL_FORCE_PORTABLE_REDUCTIONS");
    return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

ReductionMode reductionMode(const cl::Program& program) {
    try {
        const cl::Device device = program.getInfo<CL_PROGRAM_DEVICES>().at(0);
        const string options = program.getBuildInfo<CL_PROGRAM_BUILD_OPTIONS>(device);
        if (options.find("WM_WORK_GROUP_REDUCTIONS") != string::npos)
            return ReductionMode::WorkGroupCollective;
        if (options.find("WM_SUBGROUP_REDUCTIONS") != string::npos)
            return ReductionMode::Subgroup;
    } catch (const cl::Error&) {}
    return ReductionMode::Portable;
}

size_t shiftScratchBytes(const cl::Program& program, const int p, const int groupSize) {
    if (reductionMode(program) != ReductionMode::Subgroup)
        return static_cast<size_t>(17 * groupSize) * sizeof(float);
    int largest = 0;
    for (int group = 0; group < meShiftGroups(p); ++group)
        largest = std::max(largest, meGroupSlots(p, group));
    return reductionScratchBytes(program, "me_shift_sums", cl::NDRange(groupSize), largest);
}

// every kernel of program can run workgroups of groupSize on device
bool kernelsFit(cl::Program program, const cl::Device& device, const int groupSize, const int p) {
    std::vector<cl::Kernel> programKernels;
    program.createKernels(&programKernels);
    const cl_ulong localMemory = device.getInfo<CL_DEVICE_LOCAL_MEM_SIZE>();
    // the local memory check catches drivers that reserve more than the kernel's tiles, the kernel would fail at its first launch
    for (auto& kernel : programKernels) {
        const auto name = kernel.getInfo<CL_KERNEL_FUNCTION_NAME>();
        size_t scratch = 0;
        if (name == "me_shift_sums")
            scratch = shiftScratchBytes(program, p, groupSize);
        else if (name == "me_error_sequence_u_sumsq_fused")
            scratch = reductionScratchBytes(program, name.c_str(), cl::NDRange(groupSize), 1);
        else if (name == "finalize_correlation")
            scratch = 3 * groupSize * sizeof(float);
        if (scratch)
            kernel.setArg(kernel.getInfo<CL_KERNEL_NUM_ARGS>() - 1, cl::Local(scratch));
        if (kernel.getWorkGroupInfo<CL_KERNEL_WORK_GROUP_SIZE>(device) < static_cast<size_t>(groupSize) || kernel.getWorkGroupInfo<CL_KERNEL_LOCAL_MEM_SIZE>(device) > localMemory)
            return false;
    }
    return true;
}

cl::Program buildKernels(const int p) {
    auto& mgr = OclQueueManager::getInstance();
    cl::Context context = mgr.getContext();
    cl::Device device = mgr.getDevice();
    const bool forcePortable = forcePortableReductionsRequested();
    const SubgroupDialect availableDialect = forcePortable ? SubgroupDialect::None : subgroupDialect(device);
    // prefer Intel subgroup for shift sums acceleration
    // on AMD and other devices prefer work-group path, Khronos subgroup reductions had bugs on some drivers
    const bool useWorkGroupCollectives = !forcePortable && availableDialect != SubgroupDialect::Intel && supportsWorkGroupCollectives(device);
    const SubgroupDialect dialect = useWorkGroupCollectives ? SubgroupDialect::None : availableDialect;
    // native half storage passed rounding checks on Intel
    // other drivers retain integer conversion, including AMD tie-rounding workaround
    const bool nativeHalfStorage = dialect == SubgroupDialect::Intel && device.getInfo<CL_DEVICE_VENDOR_ID>() == 0x8086 && hasExtension(device.getInfo<CL_DEVICE_EXTENSIONS>(), "cl_khr_fp16");
    // use newer language only when selected core feature requires it
    const string standard = useWorkGroupCollectives || dialect == SubgroupDialect::Core ? latestOpenClStdOption(device) : openClStdOption(device);
    const string reductionOptions = (forcePortable                ? " -DWM_DISABLE_SUBGROUPS=1"
                                        : useWorkGroupCollectives ? " -DWM_WORK_GROUP_REDUCTIONS=1"
                                                                  : subgroupBuildDefine(dialect)) +
                                    string(nativeHalfStorage ? " -DWM_NATIVE_HALF_STORAGE=1" : "");
    const char* description = forcePortable ? "forced portable local-memory reductions" : useWorkGroupCollectives ? "work-group collective reductions" : subgroupDescription(dialect);
    for (int groupSize = static_cast<int>(std::min(256u, maxPow2WorkGroupSize(device))); groupSize >= 64; groupSize /= 2) {
        const string baseOptions = standard + " -DWINDOW_SIZE=" + std::to_string(p) + " -DWG_SIZE=" + std::to_string(groupSize) + " -DDT_OWN=" + std::to_string(detectionTilePatches);
        string buildLog;
        cl::Program program(context, cl::Program::Sources{halfKernels, kernels});
        if (tryBuildProgram(program, device, baseOptions + reductionOptions, buildLog)) {
            if (kernelsFit(program, device, groupSize, p)) {
                cout << "OpenCL kernel p=" << p << ": " << description << ", work-group size " << groupSize << " (" << standard << ")\n";
                return program;
            }
            continue;
        }
        if (useWorkGroupCollectives || dialect != SubgroupDialect::None) {
            cout << "NOTE: OpenCL optimized reduction kernel build failed for p=" << p << ", using portable local-memory reductions.\n";
            if (!buildLog.empty())
                cout << buildLog << "\n";
            program = cl::Program(context, cl::Program::Sources{halfKernels, kernels});
            buildLog.clear();
            if (tryBuildProgram(program, device, baseOptions + " -DWM_DISABLE_SUBGROUPS=1", buildLog) && kernelsFit(program, device, groupSize, p))
                return program;
        }
        if (!buildLog.empty())
            cout << buildLog << "\n";
    }
    throw std::runtime_error("Failed to build OpenCL kernels. Check the error messages above for details.");
}

void prepareWatermarkKernels(const int p) {
    switch (p) {
    case 3: OpenCLKernelCache<3>::getProgram(); break;
    case 5: OpenCLKernelCache<5>::getProgram(); break;
    case 7: OpenCLKernelCache<7>::getProgram(); break;
    case 9: OpenCLKernelCache<9>::getProgram(); break;
    default: throw std::invalid_argument("Unsupported value for p. Allowed p values: 3, 5, 7, 9");
    }
}

int workGroupSize(const cl::Program& program) {
    const cl::Kernel kernel(program, "me_shift_sums");
    return static_cast<int>(kernel.getWorkGroupInfo<CL_KERNEL_COMPILE_WORK_GROUP_SIZE>(program.getInfo<CL_PROGRAM_DEVICES>().at(0))[0]);
}

bool usesNativeHalfStorage(const cl::Program& program) {
    const auto device = program.getInfo<CL_PROGRAM_DEVICES>().at(0);
    return program.getBuildInfo<CL_PROGRAM_BUILD_OPTIONS>(device).find("-DWM_NATIVE_HALF_STORAGE=1") != string::npos;
}

cl::Program buildUtilityKernels() {
    auto& mgr = OclQueueManager::getInstance();
    cl::Context context = mgr.getContext();
    cl::Device device = mgr.getDevice();
    cl::Program program;
    try {
        program = cl::Program(context, utilityKernels);
        const string options = openClStdOption(device) + " -cl-unsafe-math-optimizations" +
                               std::format(" -DK_LUMA_R={:.9g}f -DK_LUMA_G={:.9g}f -DK_LUMA_B={:.9g}f", CommonUtils::kLumaR, CommonUtils::kLumaG, CommonUtils::kLumaB);
        program.build(device, options.c_str());
        return program;
    } catch (const cl::Error& e) {
        cout << "Could not build utility kernels, Reason: " << e.what() << "\n\n";
        if (e.err() != CL_BUILD_PROGRAM_FAILURE)
            throw;
        cout << program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device) << "\n";
    } catch (const std::exception& ex) { cout << ex.what() << "\n"; }
    throw std::runtime_error("Failed to build OpenCL utility kernels. Check the error messages above for details.");
}

cl::Program buildGenerationKernels() {
    auto& mgr = OclQueueManager::getInstance();
    cl::Device device = mgr.getDevice();
    cl::Program program(mgr.getContext(), cl::Program::Sources{halfKernels, generationKernels});
    const string options = openClStdOption(device) + std::format(" -DTWO_PI=0x{:a}f", CommonUtils::kTwoPi);
    string buildLog;
    if (tryBuildProgram(program, device, options, buildLog))
        return program;
    cout << buildLog << "\n";
    throw std::runtime_error("Failed to build the OpenCL watermark generation kernels. Check the error messages above for details.");
}

namespace {
// 1D generation work-group size
int generationGroupSize() { return static_cast<int>(std::min(256u, maxPow2WorkGroupSize(OclQueueManager::getInstance().getDevice()))); }
} // namespace

void launchGenerateWatermarkKernel(const std::array<uint32_t, 16>& baseState, const cl::Buffer& watermark, const int64_t numElements, cl::CommandQueue& queue) {
    cl_uint16 state;
    std::copy(baseState.begin(), baseState.end(), state.s);
    const int groupSize = generationGroupSize();
    const int64_t chachaBlocks = (numElements + 7) / 8;
    const size_t globalSize = static_cast<size_t>((chachaBlocks + groupSize - 1) / groupSize) * groupSize;
    queue.enqueueNDRangeKernel(KernelBuilder(GenerationKernelCache::getProgram(), "generate_watermark").args(state, watermark, static_cast<cl_ulong>(numElements)).build(), cl::NullRange,
        cl::NDRange(globalSize), cl::NDRange(groupSize));
}

void launchBoxMullerKernel(const cl::Buffer& randomPairs, const cl::Buffer& normals, const int pairs, cl::CommandQueue& queue) {
    const int groupSize = generationGroupSize();
    queue.enqueueNDRangeKernel(KernelBuilder(GenerationKernelCache::getProgram(), "box_muller_pairs").args(randomPairs, normals, pairs).build(), cl::NullRange, cl::NDRange(roundUp(pairs, groupSize)),
        cl::NDRange(groupSize));
}

unsigned int maxPow2WorkGroupSize(const cl::Device& device) {
    const unsigned int maxWorkGroup = static_cast<unsigned int>(device.getInfo<CL_DEVICE_MAX_WORK_GROUP_SIZE>());
    unsigned int maxValidGroup = 1024;
    while (maxValidGroup > maxWorkGroup)
        maxValidGroup >>= 1;
    return maxValidGroup;
}

std::size_t reductionScratchBytes(const cl::Program& program, const char* kernelName, const cl::NDRange& localRange, const std::size_t valuesPerReduction) {
    const auto* localSizes = localRange.get();
    std::size_t workItems = 1;
    for (std::size_t dimension = 0; dimension < localRange.dimensions(); ++dimension)
        workItems *= localSizes[dimension];

    std::size_t scratchSlots = workItems;
    try {
        const cl::Device device = program.getInfo<CL_PROGRAM_DEVICES>().at(0);
        const ReductionMode mode = reductionMode(program);
        if (mode == ReductionMode::WorkGroupCollective) {
            scratchSlots = 1;
        } else if (mode == ReductionMode::Subgroup) {
            const cl::Kernel kernel(program, kernelName);
            const std::size_t subgroupCount = kernel.getSubGroupInfo<CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE>(device, localRange);
            if (subgroupCount > 0 && subgroupCount <= workItems)
                scratchSlots = subgroupCount;
        }
    } catch (const cl::Error&) {
        // conservative work-item-sized allocation valid for either kernel path
    }
    return scratchSlots * valuesPerReduction * sizeof(float);
}

namespace {

enum class UtilityKernel : size_t { Orient = 0, U8ToFloatGray, ColMajorToRowMajor, ColMajorToInterleaved, PitchedToFloat, DeinterlacePlane, Count };

cl::Kernel& cachedUtilityKernel(const UtilityKernel id, const char* name) {
    struct Cache {
        uint64_t generation = 0;
        std::array<cl::Kernel, static_cast<size_t>(UtilityKernel::Count)> kernels;
    };
    // per-thread cache avoids locking and clSetKernelArg races across concurrent GPU threads
    thread_local Cache cache;
    const uint64_t generation = OclQueueManager::getInstance().getContextGeneration();
    if (cache.generation != generation) {
        cache.kernels = {};
        cache.generation = generation;
    }
    cl::Kernel& kernel = cache.kernels[static_cast<size_t>(id)];
    if (!kernel())
        kernel = cl::Kernel(UtilityKernelCache::getProgram(), name);
    return kernel;
}
} // namespace

void launchOrientRowMajorToColMajor(const cl::Buffer& src, const cl::Buffer& rgbDst, const cl::Buffer& grayDst, const cl::Buffer& display, const int srcWidth, const int srcHeight, const int channels,
    const int orientation, cl::CommandQueue& queue) {
    // 32x32 tiles, 32x8 work-group covers one (4 rows per work-item)
    constexpr int tileSize = 32;
    constexpr int rowsPerItem = 4;
    const bool swapAxes = orientation >= 5;
    const int width = swapAxes ? srcHeight : srcWidth;
    const int height = swapAxes ? srcWidth : srcHeight;
    cl::Kernel& kernel = cachedUtilityKernel(UtilityKernel::Orient, "orient_row_major_to_col_major");
    setArgs(kernel, src, rgbDst, grayDst, display, srcWidth, srcHeight, channels, orientation);
    queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(roundUp(width, tileSize), roundUp(height, tileSize) / rowsPerItem), cl::NDRange(tileSize, tileSize / rowsPerItem));
}

void launchU8ToFloatGray(const cl::Buffer& input, const cl::Buffer& output, const int planeSize, const int numChannels, cl::CommandQueue& queue) {
    constexpr int localSize = 256;
    const int globalSize = calculateLocalGroupsNumber(planeSize, localSize) * localSize;
    cl::Kernel& kernel = cachedUtilityKernel(UtilityKernel::U8ToFloatGray, "u8_to_float_gray");
    setArgs(kernel, input, output, planeSize, numChannels);
    queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(globalSize), cl::NDRange(localSize));
}

void launchColMajorToRowMajorU8(const cl::Buffer& src, const cl::Buffer& dst, const int width, const int height, const int channels, cl::CommandQueue& queue) {
    constexpr int tileSize = 32;
    constexpr int rowsPerItem = 4;
    cl::Kernel& kernel = cachedUtilityKernel(UtilityKernel::ColMajorToRowMajor, "col_major_to_row_major_u8");
    setArgs(kernel, src, dst, width, height);
    queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(roundUp(width, tileSize), roundUp(height, tileSize) / rowsPerItem, channels), cl::NDRange(tileSize, tileSize / rowsPerItem, 1));
}

void launchColMajorToInterleavedU8(const cl::Buffer& src, const cl::Buffer& dst, const int width, const int height, const int channels, cl::CommandQueue& queue) {
    constexpr int tileSize = 32;
    constexpr int rowsPerItem = 4;
    cl::Kernel& kernel = cachedUtilityKernel(UtilityKernel::ColMajorToInterleaved, "col_major_to_interleaved_u8");
    setArgs(kernel, src, dst, width, height, channels);
    queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(roundUp(width, tileSize), roundUp(height, tileSize) / rowsPerItem), cl::NDRange(tileSize, tileSize / rowsPerItem));
}

void launchPitchedToFloat(const cl::Buffer& src, const cl::Buffer& dst, const int width, const int height, const int pitch, cl::CommandQueue& queue) {
    constexpr int tileSize = 32;
    constexpr int rowsPerItem = 4;
    cl::Kernel& kernel = cachedUtilityKernel(UtilityKernel::PitchedToFloat, "pitched_to_float");
    setArgs(kernel, src, dst, width, height, pitch);
    queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(roundUp(width, tileSize), roundUp(height, tileSize) / rowsPerItem), cl::NDRange(tileSize, tileSize / rowsPerItem));
}

void launchDeinterlacePlane(const cl::Buffer& src, const cl::Buffer& dst, const size_t offset, const int width, const int height, const int rebuiltParity, cl::CommandQueue& queue) {
    constexpr int groupWidth = 32;
    constexpr int groupHeight = 8;
    cl::Kernel& kernel = cachedUtilityKernel(UtilityKernel::DeinterlacePlane, "deinterlace_plane");
    setArgs(kernel, src, dst, static_cast<int>(offset), width, height, rebuiltParity);
    queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(roundUp(width, groupWidth), roundUp(height, groupHeight)), cl::NDRange(groupWidth, groupHeight));
}
} // namespace cl_utils
