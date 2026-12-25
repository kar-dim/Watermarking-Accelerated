#include "BatchUtils.hpp"
#include "ImageDecoders.hpp"
#include "include/ImageBatch.hpp"
#include "include/Utf8Path.hpp"
#include "utils.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <future>
#include <latch>
#include <map>
#include <mutex>
#include <omp.h>
#include <optional>
#include <semaphore>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>
#include <windows.h>

#if defined(_USE_OPENCL_)
#include "OclQueueManager.hpp"
#include "opencl_utils.hpp"
#elif defined(_USE_CUDA_)
#include "CudaCheck.hpp"
#include "CudaStreamManager.hpp"
#include <cstring>
#include <cuda_runtime.h>
#elif defined(_USE_EIGEN_)
#include "eigen_utils.hpp"
#endif

/*!
 * \brief Shared image queue, device-local pipelines and publication of completed image files
 * \author Dimitris Karatzas
 */
namespace WatermarkCore {
namespace {
namespace fs = std::filesystem;
using namespace BatchUtils;

bool terminal(const ImageBatchState state) { return state == ImageBatchState::Completed || state == ImageBatchState::Failed || state == ImageBatchState::Cancelled; }

// part of the device or system memory for images that wait before or after the watermarking
constexpr std::size_t memoryShare(const std::size_t memoryBytes, const std::size_t maxBytes) { return std::clamp<std::size_t>(memoryBytes / 8, 1, maxBytes); }

std::size_t systemMemory() {
    MEMORYSTATUSEX status{.dwLength = sizeof(status)};
    return GlobalMemoryStatusEx(&status) ? static_cast<std::size_t>(status.ullTotalPhys) : 0;
}

// finds how many images must load at once from measured times, the best number depends on the CPU, the GPU and the image format
class LoadPlan {
  public:
    LoadPlan(const std::size_t threads, const bool saves) : threads(threads), loads(std::clamp<std::size_t>(threads / 2, 1, threads)), saves(saves) {}

    std::size_t count() const { return loads; }

    void beforeWait() {
        const std::chrono::duration<double> elapsed = Clock::now() - received;
        // the first image also creates the watermark
        if (images > 1)
            average(processSeconds, elapsed.count());
    }

    void afterLoad(const double seconds) {
        received = Clock::now();
        ++images;
        average(loadSeconds, seconds);
        if (processSeconds <= 0.0)
            return;
        // loads and saves share the CPU threads
        const double workSeconds = loadSeconds + (!saves ? 0.0 : saveSeconds > 0.0 ? saveSeconds : loadSeconds);
        const double wanted = std::min(std::ceil(loadSeconds / processSeconds) + 1.0, std::ceil(static_cast<double>(threads) * loadSeconds / workSeconds));
        loads = static_cast<std::size_t>(std::clamp(wanted, 1.0, static_cast<double>(threads)));
    }

    void afterSave(const double seconds) { average(saveSeconds, seconds); }

  private:
    using Clock = std::chrono::steady_clock;
    static void average(double& value, const double sample) { value = value > 0.0 ? (value + sample) / 2.0 : sample; }

    const std::size_t threads;
    std::size_t loads;
    const bool saves;
    std::size_t images = 0;
    double loadSeconds = 0.0;
    double processSeconds = 0.0;
    double saveSeconds = 0.0;
    Clock::time_point received;
};

// memory of an image after loading
std::size_t loadedBytes(const std::string& imageFile, const bool lumaOnly, const std::size_t limit) {
    const std::size_t pixels = ImageDecoders::pixelCount(imageFile);
    // float luma and the RGB planes
    return pixels > 0 ? pixels * (lumaOnly ? 4 : 7) : limit / 4;
}

class Queue {
  public:
    Queue(const std::vector<ImageBatchJob>& jobs, const std::vector<int>& devices, ImageBatchControl& control, ImageBatchObserver* observer)
        : control(control), observer(observer), rows(jobs.size()), owners(jobs.size(), -1), tried(jobs.size()), reported(jobs.size()) {
        std::set<std::uint64_t> ids;
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            if (!jobs[i].id || !ids.insert(jobs[i].id).second)
                throw std::invalid_argument("Image batch job IDs must be unique and nonzero");
            rows[i].id = jobs[i].id;
            rows[i].revision = 1;
            pending.push_back(i);
        }
        for (const int device : devices)
            alive.emplace(device, true);
    }

    std::optional<std::size_t> claim(const int device) {
        std::optional<std::size_t> id;
        {
            const std::lock_guard lock(mutex);
            if (control.cancelled() || !alive.at(device))
                return {};
            const auto found = std::ranges::find_if(pending, [&](const auto index) { return !tried[index].contains(device); });
            if (found == pending.end())
                return {};
            id = *found;
            pending.erase(found);
            owners[*id] = device;
            tried[*id].insert(device);
            ++active;
            auto& row = rows[*id];
            row.state = ImageBatchState::Loading;
            row.deviceIndex = device;
            row.detail.clear();
            ++row.revision;
        }
        notify(*id);
        return id;
    }

    bool wait(const int device) {
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return control.cancelled() || !alive.at(device) || !active || std::ranges::any_of(pending, [&](const auto index) { return !tried[index].contains(device); }); });
        return !control.cancelled() && alive.at(device) && !pending.empty();
    }

    void update(const std::size_t index, const ImageBatchState state, const std::string& detail = {}, const std::optional<float> correlation = {}) {
        {
            const std::lock_guard lock(mutex);
            auto& row = rows[index];
            if (terminal(row.state))
                return;
            row.state = state;
            row.detail = detail;
            row.correlation = correlation;
            ++row.revision;
            if (terminal(state) && owners[index] >= 0) {
                owners[index] = -1;
                --active;
            }
        }
        changed.notify_all();
        notify(index);
    }

    void retire(const int device, const std::string& error) {
        std::vector<std::size_t> updates;
        {
            const std::lock_guard lock(mutex);
            alive.at(device) = false;
            for (std::size_t i = 0; i < rows.size(); ++i) {
                if (owners[i] != device || terminal(rows[i].state))
                    continue;
                owners[i] = -1;
                --active;
                auto& row = rows[i];
                row.detail = error;
                row.correlation.reset();
                if (control.cancelled())
                    row.state = ImageBatchState::Cancelled;
                else if (std::ranges::any_of(alive, [&](const auto& item) { return item.second && !tried[i].contains(item.first); })) {
                    row.state = ImageBatchState::Queued;
                    row.deviceIndex = -1;
                    pending.push_back(i);
                } else
                    row.state = ImageBatchState::Failed;
                ++row.revision;
                updates.push_back(i);
            }
            if (!error.empty())
                deviceErrors.push_back(error);
        }
        changed.notify_all();
        for (const auto i : updates)
            notify(i);
    }

    void settle() {
        for (std::size_t i = 0; i < rows.size(); ++i)
            update(i, control.cancelled() ? ImageBatchState::Cancelled : ImageBatchState::Failed,
                control.cancelled()    ? "Batch cancelled"
                : deviceErrors.empty() ? "No selected device could process this image"
                                       : deviceErrors.front());
    }

    std::vector<ImageBatchUpdate> snapshot() const {
        const std::lock_guard lock(mutex);
        return rows;
    }

    void wake() { changed.notify_all(); }

    void rethrowObserverError() {
        if (observerError)
            std::rethrow_exception(observerError);
    }

  private:
    void notify(const std::size_t index) {
        if (!observer)
            return;
        const std::lock_guard reportLock(reportMutex);
        if (observerError)
            return;
        ImageBatchUpdate value;
        {
            // read the row after taking the callback lock to avoid sending an older state last
            const std::lock_guard lock(mutex);
            if (rows[index].revision <= reported[index])
                return;
            value = rows[index];
            reported[index] = value.revision;
        }
        try {
            observer->onUpdate(value);
        } catch (...) {
            observerError = std::current_exception();
            control.cancel();
            changed.notify_all();
        }
    }

    ImageBatchControl& control;
    ImageBatchObserver* observer;
    mutable std::mutex mutex;
    std::mutex reportMutex;
    std::condition_variable changed;
    std::deque<std::size_t> pending;
    std::vector<ImageBatchUpdate> rows;
    std::vector<int> owners;
    std::vector<std::set<int>> tried;
    std::vector<std::uint64_t> reported;
    std::map<int, bool> alive;
    std::vector<std::string> deviceErrors;
    std::size_t active = 0;
    std::exception_ptr observerError;
};

} // namespace

const char* imageBatchStateName(const ImageBatchState state) {
    switch (state) {
    case ImageBatchState::Queued: return "Queued";
    case ImageBatchState::Loading: return "Loading";
    case ImageBatchState::Processing: return "Processing";
    case ImageBatchState::Saving: return "Saving";
    case ImageBatchState::Completed: return "Done";
    case ImageBatchState::Failed: return "Failed";
    case ImageBatchState::Cancelled: return "Cancelled";
    }
    return "Unknown";
}

std::vector<ImageBatchJob> prepareImageBatch(const std::vector<std::string>& inputs, const std::string& outputDirectory, const bool detect, const std::string& suffix) {
    if (!detect && outputDirectory.empty())
        throw std::invalid_argument("Choose an image batch output folder");
    const auto folder = detect ? fs::path{} : normalized(pathFromUtf8(outputDirectory));
    std::set<fs::path, PathLess> reserved, seen;
    std::vector<fs::path> paths;
    for (const auto& input : inputs) {
        if (input.empty())
            throw std::invalid_argument("An image input path is empty");
        const auto path = normalized(pathFromUtf8(input));
        reserved.insert(path);
        if (seen.insert(path).second)
            paths.push_back(path);
    }
    std::vector<ImageBatchJob> jobs;
    for (const auto& input : paths) {
        std::string output;
        if (!detect) {
            const auto stem = input.stem().native() + pathFromUtf8(suffix).native();
            auto candidate = folder / (stem + input.extension().native());
            for (std::size_t number = 2; reserved.contains(candidate) || fs::exists(candidate); ++number)
                candidate = folder / (stem + L"_" + std::to_wstring(number) + input.extension().native());
            reserved.insert(candidate);
            output = utf8(candidate);
        }
        jobs.push_back({jobs.size() + 1, utf8(input), std::move(output)});
    }
    return jobs;
}
ImageBatchSummary runImageBatch(const ImageBatchSettings& settings, const std::vector<ImageBatchJob>& jobs, ImageBatchControl& control, ImageBatchObserver* observer) {
    const auto started = std::chrono::steady_clock::now();
    if (settings.password.empty())
        throw std::invalid_argument("Enter a watermark password");
    auto checkParameters = createImageSession(settings.password, settings.p, settings.psnr);
    checkParameters.reset();
    const auto selected = settings.deviceIndices.empty() ? std::vector<int>{settings.deviceIndex} : settings.deviceIndices;
    const auto names = getAvailableDevices();
    std::set<int> unique;
    for (const int device : selected) {
        if (device < 0 || device >= static_cast<int>(names.size()))
            throw std::invalid_argument("The selected image batch device is unavailable");
        if (!unique.insert(device).second)
            throw std::invalid_argument("Each image batch device must be selected once");
    }
#if defined(_USE_EIGEN_)
    if (selected.size() != 1)
        throw std::invalid_argument("Eigen image batches use one CPU worker");
#endif
    std::set<fs::path, PathLess> inputs, outputs;
    for (const auto& job : jobs) {
        if (job.inputPath.empty())
            throw std::invalid_argument("An image input path is empty");
        inputs.insert(normalized(pathFromUtf8(job.inputPath)));
    }
    for (const auto& job : jobs) {
        if (!settings.detect) {
            if (job.outputPath.empty())
                throw std::invalid_argument("An image output path is empty");
            const auto path = normalized(pathFromUtf8(job.outputPath));
            if (inputs.contains(path) || !outputs.insert(path).second)
                throw std::invalid_argument("Image batch outputs must be distinct from every input and other output");
        }
    }
    Queue queue(jobs, selected, control, observer);
    std::stop_callback wake(control.token(), [&] { queue.wake(); });
    struct Device {
        int index;
#if defined(_USE_OPENCL_)
        cl_device_id identity;
#elif defined(_USE_CUDA_)
        cudaUUID_t identity;
#endif
    };
    std::vector<Device> devices;
    if (!control.cancelled() && !jobs.empty()) {
        for (const int index : selected) {
#if defined(_USE_OPENCL_)
            devices.push_back({index, OclQueueManager::deviceHandle(index)});
#elif defined(_USE_CUDA_)
            cudaDeviceProp properties{};
            CUDA_CHECK(cudaGetDeviceProperties(&properties, index));
            devices.push_back({index, properties.uuid});
#else
            devices.push_back({index});
#endif
        }
    }
    const auto workerCount = std::max<std::size_t>(1, devices.size());
    // every image loads on one thread
    const auto loadBudget = std::max<std::size_t>(omp_get_num_procs(), workerCount);
    const auto saveBudget = std::max<std::size_t>(omp_get_max_threads(), workerCount);
    const auto maxLoads = std::max<std::size_t>(1, loadBudget / workerCount);
    const auto saveSlots = std::max<std::size_t>(1, std::min(jobs.size(), saveBudget / workerCount));
    std::counting_semaphore<> loadSlots(static_cast<std::ptrdiff_t>(loadBudget + 1));
    std::latch initialized(static_cast<std::ptrdiff_t>(devices.size()));
    std::vector<std::jthread> workers;
    try {
        for (const auto device : devices) {
            workers.emplace_back([&, device] {
                struct Arrival {
                    std::latch& initialized;
                    bool arrived = false;
                    void wait() {
                        arrived = true;
                        initialized.count_down();
                        initialized.wait();
                    }
                    ~Arrival() {
                        if (!arrived)
                            initialized.count_down();
                    }
                } arrival{initialized};
                std::string retirement;
                try {
                    if (control.cancelled()) {
                        queue.retire(device.index, {});
                        return;
                    }
                    constexpr std::size_t maxLoadedBytes = 1ull << 30;
                    // 352MB selected: two 30 MP images fit
                    constexpr std::size_t maxDeviceSaveBytes = 352ull << 20;
                    constexpr std::size_t maxHostSaveBytes = 1ull << 30;
                    std::size_t memoryBytes = 0;
#if defined(_USE_OPENCL_)
                    OclQueueManager::initialize(device.index, device.identity, false);
                    const DeviceMemoryCleanup cleanup(device.index);
                    const auto owner = OclQueueManager::current();
                    memoryBytes = owner->getDevice().getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>();
                    // compile while the first images load
                    const auto kernels = std::async(std::launch::async, [owner, p = settings.p] {
                        const OclQueueManager::Binding binding(owner);
                        cl_utils::prepareWatermarkKernels(p);
                    });
#elif defined(_USE_CUDA_)
                    cudaDeviceProp properties{};
                    CUDA_CHECK(cudaGetDeviceProperties(&properties, device.index));
                    if (std::memcmp(properties.uuid.bytes, device.identity.bytes, sizeof(properties.uuid.bytes)))
                        throw std::runtime_error("The selected CUDA adapter changed before image batch initialization");
                    CUDA_CHECK(cudaSetDevice(device.index));
                    const DeviceMemoryCleanup cleanup(device.index);
                    CudaStreamManager::getInstance().getComputeStream();
                    std::size_t totalBytes = 0;
                    CUDA_CHECK(cudaMemGetInfo(&memoryBytes, &totalBytes));
#else
                    initializeEnvironment(0);
                    const eigen_utils::ShortThreadWait shortWait;
                    memoryBytes = systemMemory();
#endif
                    const std::size_t loadedLimit = memoryShare(memoryBytes, maxLoadedBytes);
                    auto session = createImageSession(settings.password, settings.p, settings.psnr);
                    std::optional<ImageSaver> saver;
                    if (!settings.detect)
                        saver.emplace(saveSlots, ImageSaver::Memory{memoryShare(memoryBytes, maxDeviceSaveBytes), memoryShare(systemMemory(), maxHostSaveBytes)});
                    // a fast GPU must not consume a short batch while another selected GPU is still starting
                    arrival.wait();
                    LoadPlan plan(maxLoads, !settings.detect);
                    const auto reportSaves = [&](const auto& results) {
                        for (const auto& result : results) {
                            plan.afterSave(result.seconds);
                            const bool saved = result.error.empty();
                            queue.update(result.id, saved ? ImageBatchState::Completed : ImageBatchState::Failed, saved ? jobs[result.id].outputPath : result.error);
                        }
                    };
                    struct Loaded {
                        PreloadedHandle image;
                        double seconds = 0.0;
                    };
                    struct Pending {
                        std::size_t id;
                        std::size_t bytes;
                        std::future<Loaded> loaded;
                    };
                    std::deque<Pending> pending;
                    std::size_t pendingBytes = 0;
                    // a claimed job that waits until enough memory is free
                    std::optional<std::pair<std::size_t, std::size_t>> held;
                    std::vector<PreloadedHandle> spareImages;
                    const auto load = [&
#if defined(_USE_CUDA_)
                                          ,
                                          device
#elif defined(_USE_OPENCL_)
                                          ,
                                          owner
#endif
                    ](const std::size_t id, PreloadedHandle spare) {
                        loadSlots.acquire();
                        struct Release {
                            decltype(loadSlots)& slots;
                            ~Release() { slots.release(); }
                        } release{loadSlots};
                        if (control.cancelled())
                            return Loaded{};
#if defined(_USE_OPENCL_)
                        const OclQueueManager::Binding binding(owner);
#elif defined(_USE_CUDA_)
                        CUDA_CHECK(cudaSetDevice(device.index));
#endif
                        const auto loadStart = std::chrono::steady_clock::now();
                        auto image = InternalUtils::preloadImageSerial(jobs[id].inputPath, settings.detect, std::move(spare));
                        return Loaded{std::move(image), std::chrono::duration<double>(std::chrono::steady_clock::now() - loadStart).count()};
                    };
                    const auto launch = [&] {
                        if (!held) {
                            const auto claimed = queue.claim(device.index);
                            if (!claimed)
                                return false;
                            held.emplace(*claimed, loadedBytes(jobs[*claimed].inputPath, settings.detect, loadedLimit));
                        }
                        const auto [id, bytes] = *held;
                        if (!pending.empty() && (bytes > loadedLimit || pendingBytes > loadedLimit - bytes))
                            return false;
                        held.reset();
                        PreloadedHandle spare;
                        if (!spareImages.empty()) {
                            spare = std::move(spareImages.back());
                            spareImages.pop_back();
                        }
                        try {
                            pending.push_back({id, bytes, std::async(std::launch::async, load, id, std::move(spare))});
                        } catch (...) {
                            queue.update(id, ImageBatchState::Failed, "Could not start image loading");
                            throw;
                        }
                        pendingBytes += bytes;
                        return true;
                    };
                    for (;;) {
                        while (pending.size() < plan.count() && launch()) {}
                        if (pending.empty()) {
                            if (saver)
                                reportSaves(saver->finish());
                            if (!queue.wait(device.index))
                                break;
                            continue;
                        }
                        if (control.cancelled())
                            break;
                        auto next = std::move(pending.front());
                        pending.pop_front();
                        pendingBytes -= next.bytes;
                        while (pending.size() < plan.count() && launch()) {}
                        try {
                            plan.beforeWait();
                            auto [image, loadSeconds] = next.loaded.get();
                            plan.afterLoad(loadSeconds);
                            if (!image || control.cancelled()) {
                                queue.update(next.id, ImageBatchState::Cancelled, "Batch cancelled");
                                continue;
                            }
                            InternalUtils::exchangePreloadedImage(session.get(), image);
#if defined(_USE_EIGEN_)
                            spareImages.push_back(std::move(image));
#else
                            image.reset();
#endif
                            queue.update(next.id, ImageBatchState::Processing);
                            if (settings.detect) {
                                const auto correlation = detectLoadedImage(session.get());
                                queue.update(next.id, ImageBatchState::Completed, {}, correlation);
                            } else {
                                embedImage(session.get());
                                queue.update(next.id, ImageBatchState::Saving);
                                saver->saveNewFile(session.get(), jobs[next.id].outputPath, next.id);
                                reportSaves(saver->takeFinished());
                            }
                        } catch (const std::exception& error) {
                            if (lostDevice(error)) {
                                retirement = error.what();
                                break;
                            }
                            queue.update(next.id, ImageBatchState::Failed, error.what());
                        }
                    }
                    // a retired worker releases all loads and saves before another GPU can retry its unfinished jobs
                    pending.clear();
                    if (saver)
                        reportSaves(saver->finish());
                } catch (const std::exception& error) { retirement = error.what(); } catch (...) {
                    retirement = "Image batch worker failed";
                }
                queue.retire(device.index, retirement);
            });
        }
    } catch (...) {
        control.cancel();
        initialized.count_down(static_cast<std::ptrdiff_t>(devices.size() - workers.size()));
        workers.clear();
        throw;
    }
    workers.clear();
    queue.settle();
    queue.rethrowObserverError();
    ImageBatchSummary result;
    result.results = queue.snapshot();
    for (const auto& row : result.results) {
        result.succeeded += row.state == ImageBatchState::Completed;
        result.failed += row.state == ImageBatchState::Failed;
        result.cancelled += row.state == ImageBatchState::Cancelled;
    }
    result.elapsedSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return result;
}
} // namespace WatermarkCore
