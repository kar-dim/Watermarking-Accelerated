#pragma once
#include <algorithm>

/*!
 *  \brief  Shared ME autocorrelation shift layout constants and index helpers
 *  \author Dimitris Karatzas
 */

#if defined(__CUDACC__)
#define WM_ME_HD __host__ __device__
#else
#define WM_ME_HD
#endif

template <int p>
struct MeShiftLayout {
    static constexpr int pad = p / 2;
    static constexpr int windowSize = p * p;
    static constexpr int windowCenter = windowSize / 2;
    static constexpr int localSize = windowSize - 1;
    static constexpr int maxShift = p - 1;
    static constexpr int shiftSpan = (2 * maxShift) + 1;
    // unique shift directions where dc > 0 or dc == 0 with dr >= 0
    static constexpr int numShifts = ((shiftSpan * shiftSpan) + 1) / 2;
    // the slot after the shifts holds the sum of the centered pixels
    static constexpr int firstOrderSlot = numShifts;
    static constexpr int numSlots = numShifts + 1;
    static constexpr int borderSize = 4 * pad;
    static constexpr int borderRowsOffset = numSlots;
    static constexpr int borderColsOffset = numSlots + (numSlots * borderSize);
    static constexpr int shiftSumsSize = numSlots * (1 + (2 * borderSize));
    // only the sums need clearing because each image overwrites the center
    static constexpr int centerSlot = shiftSumsSize;
    static constexpr int shiftSumsBufferSize = shiftSumsSize + 1;
    // scaling by a power of two avoids extra rounding
    static constexpr float fixedScale = 16384.0f;
    static constexpr int solverSystemSize = ((localSize * (localSize + 1)) / 2) + localSize;

    WM_ME_HD static constexpr int shiftIndex(const int dr, const int dc) { return dc == 0 ? dr : (maxShift + 1) + ((dc - 1) * shiftSpan) + (dr + maxShift); }
    WM_ME_HD static constexpr int firstShift(const int dc) { return dc == 0 ? 0 : shiftIndex(-maxShift, dc); }
    static constexpr int shiftGroups = p >= 9 ? 3 : (p >= 7 ? 2 : 1);
    static constexpr int interiorCols = p >= 7 ? 2 : 1;
    static constexpr int interiorRun = 8;
    WM_ME_HD static constexpr int groupFirstDc(const int group) { return (group * (maxShift + 1)) / shiftGroups; }
    WM_ME_HD static constexpr int shiftEnd(const int dc) { return dc > maxShift ? numSlots : firstShift(dc); }
    static constexpr bool copyBorderRows = p >= 7;
    static constexpr int borderCopyRows = 6 * pad;
    // for 8-bit pixels, even the largest sum fits exactly in a float (16 * 16 * 255^2 < 2^24)
    static constexpr int maxTasksPerThread = 16;

    static int interiorBlocksPerGroup(const int rows, const int cols, const int residentBlocks, const int borderBlocks, const int blockSize) {
        const int slots = std::max((4 * borderBlocks <= residentBlocks ? residentBlocks - borderBlocks : residentBlocks) / shiftGroups, 1);
        const int tasks = ((rows + interiorRun - 1) / interiorRun) * ((cols - (2 * pad) + interiorCols - 1) / interiorCols);
        const int accurate = (tasks + (blockSize * maxTasksPerThread) - 1) / (blockSize * maxTasksPerThread);
        // round up to keep the GPU busy in the last wave
        const int blocks = ((std::max(accurate, slots) + slots - 1) / slots) * slots;
        return std::max(std::min(blocks, (tasks + blockSize - 1) / blockSize), 1);
    }
#if defined(__CUDACC__)
    __device__ static int borderToCoord(const int border, const int size) { return border < 2 * pad ? border - pad : size - (3 * pad) + border; }
    __device__ static int borderCopyRow(const int row, const int height) { return row < borderCopyRows / 2 ? row : row - height + borderCopyRows; }
#endif
};

constexpr int meShiftGroups(const int p) { return p >= 9 ? 3 : (p >= 7 ? 2 : 1); }
constexpr int meFirstShift(const int p, const int dc) { return dc == 0 ? 0 : p + ((dc - 1) * ((2 * p) - 1)); }
// only the last group needs an extra slot for the pixel sum
constexpr int meGroupSlots(const int p, const int group) {
    const int groups = meShiftGroups(p);
    return meFirstShift(p, ((group + 1) * p) / groups) - meFirstShift(p, (group * p) / groups) + (group + 1 == groups ? 1 : 0);
}
