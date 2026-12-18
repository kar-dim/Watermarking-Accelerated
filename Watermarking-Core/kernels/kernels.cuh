#pragma once
#include "common_utils.hpp"
#include "../MeShiftLayout.hpp"
#include <cstdint>
#include <cub/block/block_reduce.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "utility_kernels.cuh"
#include <device_launch_parameters.h>
#include <type_traits>

/*!
 *  \brief  CUDA device helper functions, atomic fixed-point conversions, and block reduction types
 *  \author Dimitris Karatzas
 */

// convert float to fixed point uint64 for deterministic atomic additions
__device__ inline uint64_t toScaledUint64(float value) { return static_cast<uint64_t>(value * 1000000000.0f); }
__device__ inline float toUnscaledFloat(uint64_t value) { return static_cast<float>(value * 1.0e-9f); }

inline constexpr float kMeMaskPrescale = 1.0f / 255.0f;

// max functor for CUB block reductions
struct MaxOp {
    __device__ __forceinline__ float operator()(const float a, const float b) const { return fmaxf(a, b); }
};

// stores the three correlation sums reduced together by CUB
struct CorrelationData {
    float dot;
    float normU;
    float normZ;
    __device__ __forceinline__ CorrelationData operator+(const CorrelationData& other) const { return {dot + other.dot, normU + other.normU, normZ + other.normZ}; }
};

// converts a packed lower triangular index to row and column coordinates
__device__ inline int2 packedToRowCol(const int k) {
    // inverse triangular formula to find row coordinate
    const int r = __float2int_rd(0.5f * (sqrtf(1.0f + 8.0f * k) - 1.0f));
    const int c = k - (r * (r + 1)) / 2;
    return make_int2(r, c);
}

// clamps a value between lower and upper bounds
inline __device__ float clamp(float f, float a, float b) { return fmaxf(a, fminf(f, b)); }
inline __device__ int clamp(int f, int a, int b) { return max(a, min(f, b)); }

// fills shared memory with the image tile around block outputs with clamped edges
// loads all values into registers first before writing to shared memory
template <int p, int shDimFast, int shDimSlow, int THREADS>
__device__ __forceinline__ void fillBlock(const float* __restrict__ input, float* __restrict__ sharedMem, const int tileSlow0, const int tileFast0, const int width, const int height) {
    constexpr int pad = p / 2;
    constexpr int totalElements = shDimFast * shDimSlow;
    constexpr int iterations = (totalElements + THREADS - 1) / THREADS;

    const int baseGlobalX = tileSlow0 - pad;
    const int baseGlobalY = tileFast0 - pad;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    float values[iterations];
#pragma unroll
    for (int it = 0; it < iterations; it++) {
        const int i = tid + (it * THREADS);
        if (i < totalElements) {
            const int r = i % shDimFast;
            const int c = i / shDimFast;
            const int globalX = clamp(baseGlobalX + c, 0, width - 1);
            const int globalY = clamp(baseGlobalY + r, 0, height - 1);
            values[it] = input[globalX * height + globalY];
        }
    }
#pragma unroll
    for (int it = 0; it < iterations; it++) {
        const int i = tid + (it * THREADS);
        if (i < totalElements)
            sharedMem[i] = values[it];
    }
}

// prediction error tile where each thread processes 4 rows by 2 columns
// reuses loaded window columns across outputs while keeping coefficients in registers
template <int p>
struct ErrorTile {
    static constexpr int pad = p / 2;
    static constexpr int coeffsSize = (p * p) - 1;
    static constexpr int threads = 256;
    static constexpr int rows = 4; // rows per thread along fast dimension
    static constexpr int cols = 2; // columns per thread along slow dimension
    // warp threads cover tile rows while warps step across columns
    static constexpr int tileFast = 32 * rows;
    static constexpr int tileSlow = (threads / 32) * cols;
    // per-thread column window rounded up to float4 alignment
    static constexpr int windowFast = ((rows + (2 * pad) + 3) / 4) * 4;
    // shared memory tile sized to cover padded windows across all threads
    static constexpr int shFast = tileFast - rows + windowFast;
    static constexpr int shSlow = tileSlow + (2 * pad);

    __host__ static dim3 grid(const int width, const int height) { return dim3((height + tileFast - 1) / tileFast, (width + tileSlow - 1) / tileSlow); }
};

// loads prediction coefficients into registers using float4 loads
template <int p>
__device__ __forceinline__ void loadCoefficients(const float* __restrict__ coeffs, float (&coef)[ErrorTile<p>::coeffsSize]) {
#pragma unroll
    for (int v = 0; v < ErrorTile<p>::coeffsSize / 4; v++) {
        const float4 c = __ldg(reinterpret_cast<const float4*>(coeffs) + v);
        coef[(4 * v) + 0] = c.x;
        coef[(4 * v) + 1] = c.y;
        coef[(4 * v) + 2] = c.z;
        coef[(4 * v) + 3] = c.w;
    }
}

// computes prediction errors for all outputs assigned to this thread, STRIDE: the rows of a region column
template <int p, int STRIDE = ErrorTile<p>::shFast>
__device__ __forceinline__ void predictionErrorTile(
    const float* __restrict__ region, const float (&coef)[ErrorTile<p>::coeffsSize], const int slow0, const int fast0, float (&error)[ErrorTile<p>::cols][ErrorTile<p>::rows]) {
    using T = ErrorTile<p>;
    constexpr int center = (p * p) / 2;
    float dot[T::cols][T::rows] = {};
    float pixel[T::cols][T::rows];
    // maps window column wc to output column c
#pragma unroll
    for (int wc = 0; wc < p + T::cols - 1; wc++) {
        float window[T::windowFast];
        const float4* src = reinterpret_cast<const float4*>(region + ((slow0 + wc) * STRIDE) + fast0);
#pragma unroll
        for (int v = 0; v < T::windowFast / 4; v++) {
            const float4 value = src[v];
            window[(4 * v) + 0] = value.x;
            window[(4 * v) + 1] = value.y;
            window[(4 * v) + 2] = value.z;
            window[(4 * v) + 3] = value.w;
        }
#pragma unroll
        for (int c = 0; c < T::cols; c++) {
            const int i = wc - c;
            if (i < 0 || i >= p)
                continue;
#pragma unroll
            for (int j = 0; j < p; j++) {
                const int k = (i * p) + j;
                if (k == center) {
#pragma unroll
                    for (int r = 0; r < T::rows; r++)
                        pixel[c][r] = window[r + j];
                    continue;
                }
#pragma unroll
                for (int r = 0; r < T::rows; r++)
                    dot[c][r] += coef[k - (k > center)] * window[r + j];
            }
        }
    }
#pragma unroll
    for (int c = 0; c < T::cols; c++)
#pragma unroll
        for (int r = 0; r < T::rows; r++)
            error[c][r] = pixel[c][r] - dot[c][r];
}

// stores 4 half values packed into an 8-byte structure
struct alignas(8) Half4 {
    __half2 lo, hi;
};
__device__ __forceinline__ float4 toFloat4(const Half4 v) {
    const float2 lo = __half22float2(v.lo);
    const float2 hi = __half22float2(v.hi);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}
__device__ __forceinline__ float roundToHalf(const float value) { return __half2float(__float2half_rn(value)); }

// loads 4 consecutive rows with one 8-byte load when aligned or scalar reads otherwise
__device__ __forceinline__ float4 loadRows4(const __half* __restrict__ input, const int x, const int y0, const int height) {
    const int idx = (x * height) + y0;
    if ((height & 3) == 0)
        return y0 < height ? toFloat4(*reinterpret_cast<const Half4*>(input + idx)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(y0 < height ? __half2float(input[idx]) : 0.0f, y0 + 1 < height ? __half2float(input[idx + 1]) : 0.0f, y0 + 2 < height ? __half2float(input[idx + 2]) : 0.0f,
        y0 + 3 < height ? __half2float(input[idx + 3]) : 0.0f);
}
__device__ __forceinline__ void storeRows4(__half* __restrict__ output, const int x, const int y0, const int height, const float4 value) {
    const int idx = (x * height) + y0;
    if ((height & 3) == 0) {
        if (y0 < height)
            *reinterpret_cast<Half4*>(output + idx) = {__floats2half2_rn(value.x, value.y), __floats2half2_rn(value.z, value.w)};
        return;
    }
    const float v[4] = {value.x, value.y, value.z, value.w};
#pragma unroll
    for (int r = 0; r < 4; r++)
        if (y0 + r < height)
            output[idx + r] = __float2half_rn(v[r]);
}

// prepares shared memory tile and coefficients, returning thread start coordinates
template <int p>
__device__ __forceinline__ int2 setupErrorTile(
    const float* __restrict__ input, const float* __restrict__ coeffs, float* __restrict__ region, float (&coef)[ErrorTile<p>::coeffsSize], const int width, const int height) {
    using T = ErrorTile<p>;
    const int tileSlow0 = blockIdx.y * T::tileSlow;
    const int tileFast0 = blockIdx.x * T::tileFast;
    fillBlock<p, T::shFast, T::shSlow, T::threads>(input, region, tileSlow0, tileFast0, width, height);
    loadCoefficients<p>(coeffs, coef);
    __syncthreads();
    return make_int2(tileSlow0 + ((threadIdx.x / 32) * T::cols), tileFast0 + ((threadIdx.x % 32) * T::rows));
}

// computes prediction error, creates u = (|e| / 255) * w, and tracks energy sums
template <int p>
__global__ void __launch_bounds__(ErrorTile<p>::threads) me_error_sequence_u_sumsq_fused(const float* __restrict__ input, const __half* __restrict__ w, __half* __restrict__ u,
    const float* __restrict__ coeffs, uint64_t* __restrict__ globalSumSqMax, const int width, const int height, const int* __restrict__ stopFlag) {
    using T = ErrorTile<p>;
    using BlockReduceT = cub::BlockReduce<float, T::threads, cub::BLOCK_REDUCE_WARP_REDUCTIONS>;
    __shared__ typename BlockReduceT::TempStorage sumStorage;
    __shared__ typename BlockReduceT::TempStorage maxStorage;
    __shared__ alignas(16) float region[T::shSlow * T::shFast];
    float coef[T::coeffsSize];
    const int2 origin = setupErrorTile<p>(input, coeffs, region, coef, width, height);

    float error[T::cols][T::rows] = {};
    if (!(*stopFlag)) // skip computation if system solve failed
        predictionErrorTile<p>(region, coef, (threadIdx.x / 32) * T::cols, (threadIdx.x % 32) * T::rows, error);
    // outputs outside image bounds contribute zero
    float threadSumSq = 0.0f;
    float threadMax = 0.0f;
#pragma unroll
    for (int c = 0; c < T::cols; c++) {
        if (origin.x + c >= width)
            continue;
        const float4 wv = loadRows4(w, origin.x + c, origin.y, height);
        const float wr[4] = {wv.x, wv.y, wv.z, wv.w};
        float uv[4];
#pragma unroll
        for (int r = 0; r < T::rows; r++) {
            const float absError = origin.y + r < height ? fabsf(error[c][r]) : 0.0f;
            uv[r] = roundToHalf(absError * kMeMaskPrescale * wr[r]);
            threadSumSq += uv[r] * uv[r];
            threadMax = fmaxf(threadMax, absError);
        }
        storeRows4(u, origin.x + c, origin.y, height, make_float4(uv[0], uv[1], uv[2], uv[3]));
    }

    // block reductions for sum and maximum, followed by atomic updates
    const float blockTotalSq = BlockReduceT(sumStorage).Sum(threadSumSq);
    const float blockMax = BlockReduceT(maxStorage).Reduce(threadMax, MaxOp{});
    if (threadIdx.x == 0) {
        atomicAdd(globalSumSqMax, toScaledUint64(blockTotalSq));
        atomicMax(reinterpret_cast<unsigned long long*>(globalSumSqMax + 1), static_cast<unsigned long long>(__float_as_uint(blockMax)));
    }
}

// detection tile: the prediction error e of the image is computed on the tile and a halo around it, then the prediction error of |e| * w
// (the ME mask times the watermark, not divided by max|e|: the correlation does not depend on the scale) and the correlation sums
template <int p>
struct DetectTile {
    using T = ErrorTile<p>;
    static constexpr int pad = p / 2;
    static constexpr int threads = 256;
    // tile patches per thread
    static constexpr int own = 2;
    static constexpr int warpsSlow = (threads / 32) * T::cols;
    static constexpr int tileSlow = own * warpsSlow;
    static constexpr int ownPatches = own * threads;
    // halo in whole patches: the tile's own patches stay patches of the grown tile
    static constexpr int haloSlow = ((pad + T::cols - 1) / T::cols) * T::cols;
    static constexpr int haloFast = ((pad + T::rows - 1) / T::rows) * T::rows;
    static constexpr int patchesFast = (T::tileFast + (2 * haloFast)) / T::rows;
    static constexpr int tilePatchesFast = T::tileFast / T::rows;
    static constexpr int tilePatchesSlow = tileSlow / T::cols;
    static constexpr int sidePatchesSlow = haloSlow / T::cols;
    static constexpr int sidePatches = 2 * sidePatchesSlow * patchesFast;
    static constexpr int patches = ownPatches + sidePatches + (2 * (haloFast / T::rows) * tilePatchesSlow);
    // image tile around the grown tile, windows of the patches start at multiples of 4 rows
    static constexpr int imageFast = (patchesFast * T::rows) - T::rows + T::windowFast;
    static constexpr int imageSlow = tileSlow + (2 * haloSlow) + (2 * pad);
    static constexpr int maskedFast = T::shFast;
    static constexpr int maskedSlow = tileSlow + (2 * haloSlow);
    static constexpr int tileSize = imageSlow * imageFast > maskedSlow* maskedFast ? imageSlow* imageFast : maskedSlow* maskedFast;
    static constexpr int rounds = (patches + threads - 1) / threads;

    __host__ static dim3 grid(const int width, const int height) { return dim3((height + T::tileFast - 1) / T::tileFast, (width + tileSlow - 1) / tileSlow); }

    // patch on the grown tile: the threads' tile patches first, then the patches around the tile
    __device__ static __forceinline__ int2 patchPosition(const int patch) {
        if (patch < ownPatches)
            return make_int2(sidePatchesSlow + (patch / tilePatchesFast), (haloFast / T::rows) + (patch % tilePatchesFast));
        const int halo = patch - ownPatches;
        if (halo < sidePatches) {
            const int side = halo / patchesFast;
            return make_int2(side < sidePatchesSlow ? side : side + tilePatchesSlow, halo % patchesFast);
        }
        const int above = halo - sidePatches;
        const int row = above / tilePatchesSlow;
        return make_int2(sidePatchesSlow + (above % tilePatchesSlow), row < haloFast / T::rows ? row : row + tilePatchesFast);
    }
};

// |e| * w of a patch where its first output is at (x0,y0). 0 outside the image, replaced later by the nearest image pixel
template <int p>
__device__ __forceinline__ void maskPatch(const __half* __restrict__ w, const float (&e)[ErrorTile<p>::cols][ErrorTile<p>::rows], const int x0, const int y0, const int width, const int height,
    float (&masked)[ErrorTile<p>::cols][ErrorTile<p>::rows]) {
#pragma unroll
    for (int c = 0; c < ErrorTile<p>::cols; c++) {
        const float4 wv = (x0 + c >= 0 && x0 + c < width && y0 >= 0) ? loadRows4(w, x0 + c, y0, height) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float wr[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int r = 0; r < ErrorTile<p>::rows; r++)
            masked[c][r] = fabsf(e[c][r]) * wr[r];
    }
}

// detection in one kernel, e never leaves the block. The last finished block writes the correlation
template <int p>
__global__ void __launch_bounds__(DetectTile<p>::threads)
    detect_correlation_fused(const float* __restrict__ input, const __half* __restrict__ w, const float* __restrict__ coeffs, float* __restrict__ partialDots, float* __restrict__ partialNormU,
        float* __restrict__ partialNormZ, unsigned int* __restrict__ blockCounter, float* __restrict__ correlation, const int width, const int height, const int* __restrict__ stopFlag) {
    using T = ErrorTile<p>;
    using D = DetectTile<p>;
    static_assert(D::tilePatchesFast == 32, "a warp covers the 32 row patches of a column pair");
    using BlockReduceT = cub::BlockReduce<CorrelationData, D::threads, cub::BLOCK_REDUCE_WARP_REDUCTIONS>;
    __shared__ typename BlockReduceT::TempStorage temp_storage;
    __shared__ alignas(16) float tile[D::tileSize];
    float coef[T::coeffsSize];
    const int tileSlow0 = blockIdx.y * D::tileSlow;
    const int tileFast0 = blockIdx.x * T::tileFast;
    // first grown tile column and first masked row in the image
    const int slow0 = tileSlow0 - D::haloSlow;
    const int maskedFast0 = tileFast0 - D::pad;
    // fillBlock starts pad before the origin it is given
    fillBlock<p, D::imageFast, D::imageSlow, D::threads>(input, tile, slow0, tileFast0 - D::haloFast, width, height);
    loadCoefficients<p>(coeffs, coef);
    __syncthreads();

    // out-of-bounds pixels or failed solves contribute zero
    CorrelationData threadData = {0.0f, 0.0f, 0.0f};
    if (!(*stopFlag)) {
        // e of the own tile patches and |e| * w of the halo patches wait in registers until no thread reads the image tile
        float eu[D::own][T::cols][T::rows];
        float masked[D::rounds][T::cols][T::rows];
#pragma unroll
        for (int round = 0; round < D::rounds; round++) {
            const int patch = threadIdx.x + (round * D::threads);
            if (patch < D::patches) {
                const int2 position = D::patchPosition(patch);
                if (round < D::own) {
                    predictionErrorTile<p, D::imageFast>(tile, coef, position.x * T::cols, position.y * T::rows, eu[round]);
                } else {
                    float e[T::cols][T::rows];
                    predictionErrorTile<p, D::imageFast>(tile, coef, position.x * T::cols, position.y * T::rows, e);
                    maskPatch<p>(w, e, slow0 + (position.x * T::cols), tileFast0 - D::haloFast + (position.y * T::rows), width, height, masked[round]);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int round = 0; round < D::rounds; round++) {
            const int patch = threadIdx.x + (round * D::threads);
            if (patch < D::patches) {
                const int2 position = D::patchPosition(patch);
                // own patches load w after the barrier, their |e| * w would need 8 more registers each
                if (round < D::own)
                    maskPatch<p>(w, eu[round], slow0 + (position.x * T::cols), tileFast0 - D::haloFast + (position.y * T::rows), width, height, masked[round]);
                const int row0 = (position.y * T::rows) - D::haloFast + D::pad;
#pragma unroll
                for (int c = 0; c < T::cols; c++) {
#pragma unroll
                    for (int r = 0; r < T::rows; r++)
                        if (row0 + r >= 0 && row0 + r < D::maskedFast)
                            tile[(((position.x * T::cols) + c) * D::maskedFast) + row0 + r] = masked[round][c][r];
                }
            }
        }
        __syncthreads();
        // |e| * w repeats the nearest image pixel (clamped reads) and the rows above/below the image part of the tile first, then the columns left/right
        const int insideSlow0 = max(-slow0, 0), insideSlow1 = min(width - slow0, D::maskedSlow);
        const int insideFast0 = max(-maskedFast0, 0), insideFast1 = min(height - maskedFast0, D::maskedFast);
        const int ringSlow0 = max(insideSlow0 - D::pad, 0), ringSlow1 = min(insideSlow1 + D::pad, D::maskedSlow);
        const int ringFast0 = max(insideFast0 - D::pad, 0), ringFast1 = min(insideFast1 + D::pad, D::maskedFast);
        const int rowsAbove = insideFast0 - ringFast0, outsideRows = rowsAbove + (ringFast1 - insideFast1);
        const int colsLeft = insideSlow0 - ringSlow0, outsideCols = colsLeft + (ringSlow1 - insideSlow1);
        const int rowElements = outsideRows * (ringSlow1 - ringSlow0);
        const int outsideElements = rowElements + (outsideCols * (insideFast1 - insideFast0));
        if (outsideElements > 0) {
            for (int i = threadIdx.x; i < outsideElements; i += D::threads) {
                int c, r;
                if (i < rowElements) {
                    c = ringSlow0 + (i / outsideRows);
                    const int k = i % outsideRows;
                    r = k < rowsAbove ? ringFast0 + k : insideFast1 + (k - rowsAbove);
                } else {
                    r = insideFast0 + ((i - rowElements) / outsideCols);
                    const int k = (i - rowElements) % outsideCols;
                    c = k < colsLeft ? ringSlow0 + k : insideSlow1 + (k - colsLeft);
                }
                tile[(c * D::maskedFast) + r] = tile[(clamp(c, insideSlow0, insideSlow1 - 1) * D::maskedFast) + clamp(r, insideFast0, insideFast1 - 1)];
            }
            __syncthreads();
        }

#pragma unroll
        for (int own = 0; own < D::own; own++) {
            const int slow = ((threadIdx.x / 32) * T::cols) + (own * D::warpsSlow);
            float ez[T::cols][T::rows];
            predictionErrorTile<p, D::maskedFast>(tile, coef, D::haloSlow - D::pad + slow, (threadIdx.x % 32) * T::rows, ez);
            const int2 origin = make_int2(tileSlow0 + slow, tileFast0 + ((threadIdx.x % 32) * T::rows));
#pragma unroll
            for (int c = 0; c < T::cols; c++) {
                if (origin.x + c >= width)
                    continue;
#pragma unroll
                for (int r = 0; r < T::rows; r++) {
                    const bool inside = origin.y + r < height;
                    const float e = inside ? eu[own][c][r] : 0.0f;
                    const float z = inside ? ez[c][r] : 0.0f;
                    threadData.dot += e * z;
                    threadData.normU += e * e;
                    threadData.normZ += z * z;
                }
            }
        }
    }

    // thread 0 writes block reduction totals
    __shared__ bool isLastBlock;
    const int numBlocks = gridDim.x * gridDim.y;
    const CorrelationData blockSum = BlockReduceT(temp_storage).Sum(threadData);
    if (threadIdx.x == 0) {
        const int blockIdxFlat = blockIdx.y * gridDim.x + blockIdx.x;
        partialDots[blockIdxFlat] = blockSum.dot;
        partialNormU[blockIdxFlat] = blockSum.normU;
        partialNormZ[blockIdxFlat] = blockSum.normZ;
        // ensure block results are visible before atomic counter increment
        __threadfence();
        isLastBlock = atomicAdd(blockCounter, 1u) == static_cast<unsigned int>(numBlocks - 1);
    }
    __syncthreads();
    if (!isLastBlock)
        return;

    // final block sums all block outputs and writes normalized correlation
    CorrelationData total = {0.0f, 0.0f, 0.0f};
    for (int i = threadIdx.x; i < numBlocks; i += D::threads) {
        total.dot += __ldcg(partialDots + i);
        total.normU += __ldcg(partialNormU + i);
        total.normZ += __ldcg(partialNormZ + i);
    }
    const CorrelationData sum = BlockReduceT(temp_storage).Sum(total);
    if (threadIdx.x == 0) {
        const float normU = sqrtf(sum.normU);
        const float normZ = sqrtf(sum.normZ);
        *correlation = (normU > 1e-12f && normZ > 1e-12f) ? (sum.dot / (normU * normZ)) : 0.0f;
        *blockCounter = 0; // reset counter for next launch
    }
}

// converts solver variable index to row-major coefficient index
template <int p>
__device__ __forceinline__ int coefficientIndex(const int k) {
    constexpr int center = (p * p) / 2;
    constexpr int p2_minus_1 = ((p * p) - 1);

    const int kPixel = k + (k >= center);
    const int r = kPixel / p;
    const int originalPixel = (kPixel * p) - (r * p2_minus_1);
    return originalPixel - (originalPixel > center);
}

// emulated double precision using two floats (hi + lo) for roughly 48 bits of precision
struct FloatFloat {
    float hi, lo;

    FloatFloat() = default;
    __device__ __forceinline__ FloatFloat(const float value) : hi(value), lo(0.0f) {}
    __device__ __forceinline__ FloatFloat(const float h, const float l) : hi(h), lo(l) {}

    // exact sum of two floats using Dekker addition
    __device__ static __forceinline__ FloatFloat twoSum(const float a, const float b) {
        const float s = a + b;
        const float v = s - a;
        return {s, (a - (s - v)) + (b - v)};
    }
    // fast exact sum when magnitude of a is greater than or equal to b
    __device__ static __forceinline__ FloatFloat quickTwoSum(const float a, const float b) {
        const float s = a + b;
        return {s, b - (s - a)};
    }
    // exact product of two floats using FMA
    __device__ static __forceinline__ FloatFloat twoProd(const float a, const float b) {
        const float p = a * b;
        return {p, fmaf(a, b, -p)};
    }
    // exact conversion from uint64 to float-float
    __device__ static __forceinline__ FloatFloat fromUint64(const uint64_t value) {
        const float h = __ull2float_rn(value);
        return quickTwoSum(h, static_cast<float>(static_cast<long long>(value) - static_cast<long long>(h)));
    }

    __device__ __forceinline__ explicit operator float() const { return hi + lo; }
    __device__ __forceinline__ friend FloatFloat operator*(const FloatFloat a, const FloatFloat b) {
        FloatFloat p = twoProd(a.hi, b.hi);
        p.lo = fmaf(a.hi, b.lo, fmaf(a.lo, b.hi, p.lo));
        return quickTwoSum(p.hi, p.lo);
    }
    // computes c - a * b with fast error compensation for Cholesky updates
    __device__ __forceinline__ friend FloatFloat fnma(const FloatFloat a, const FloatFloat b, const FloatFloat c) {
        const float ph = __fmul_rn(a.hi, b.hi); // fmul_rn on purpose
        const float pl = fmaf(a.hi, b.lo, fmaf(a.lo, b.hi, fmaf(a.hi, b.hi, -ph)));
        const FloatFloat s = twoSum(c.hi, -ph);
        return quickTwoSum(s.hi, s.lo + (c.lo - pl));
    }
    // fast reciprocal square root refined with one float-float Newton step
    __device__ __forceinline__ friend FloatFloat rsqrt(const FloatFloat v) {
        const float h = rsqrtf(v.hi);
        const FloatFloat vh2 = v * twoProd(h, h);
        const float r = (1.0f - vh2.hi) - vh2.lo;
        return quickTwoSum(h, __fmul_rn(0.5f * h, r)); // fmul_rn on purpose
    }
    __device__ __forceinline__ friend FloatFloat shfl(const FloatFloat v, const int srcLane) { return {__shfl_sync(0xffffffffu, v.hi, srcLane), __shfl_sync(0xffffffffu, v.lo, srcLane)}; }
};

// reads an image pixel with edge clamping
__device__ __forceinline__ float clampedPixel(const float* __restrict__ input, const int r, const int c, const int width, const int height) {
    return input[(static_cast<size_t>(clamp(c, 0, width - 1)) * height) + clamp(r, 0, height - 1)];
}

// removing the sample mean keeps small differences from getting rounding away
// we use integers to get the same mean in every block
__device__ __forceinline__ float centerValue(const float* __restrict__ input, const int width, const int height) {
    int sum = 0;
#pragma unroll
    for (int i = 1; i < 8; i += 2) {
#pragma unroll
        for (int j = 1; j < 8; j += 2)
            sum += static_cast<int>(input[(static_cast<size_t>((j * width) / 8) * height) + ((i * height) / 8)] + 0.5f);
    }
    return static_cast<float>((sum + 8) / 16);
}

// unsigned atomic adds work for negative sums (in two's complement)
template <int p>
__device__ __forceinline__ uint64_t toFixed(const float value) {
    return static_cast<uint64_t>(__float2ll_rn(value * MeShiftLayout<p>::fixedScale));
}

// reduces thread sums in the block and updates global output with atomic adds
template <int p, int NUM>
__device__ __forceinline__ void reduceShiftSums(const float (&sums)[NUM], uint64_t* __restrict__ output, const int stride, float* __restrict__ warpSums) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < NUM; i++) {
        float v = sums[i];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
        if (lane == 0)
            warpSums[(warp * NUM) + i] = v;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < NUM; i += blockDim.x) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; w++)
            v += warpSums[(w * NUM) + i];
        atomicAdd(output + (i * stride), toFixed<p>(v));
    }
}

// loads N consecutive floats with aligned float4 loads, OFF is the misalignment of "span" in floats (the 16-byte chunks also cover
// up to 3 floats before and after the span)
template <int OFF, int N>
__device__ __forceinline__ void loadSpanChunks(const float* __restrict__ span, float (&out)[N]) {
    const float4* chunks = reinterpret_cast<const float4*>(span - OFF);
#pragma unroll
    for (int q = 0; q < (OFF + N + 3) / 4; q++) {
        const float4 f = chunks[q];
        const float v[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
        for (int i = 0; i < 4; i++)
            if ((4 * q) + i - OFF >= 0 && (4 * q) + i - OFF < N)
                out[(4 * q) + i - OFF] = v[i];
    }
}
// same, for a column span at any float alignment (column heights that are not a multiple of 4)
template <int N>
__device__ __forceinline__ void loadSpan(const float* __restrict__ span, float (&out)[N]) {
    switch ((reinterpret_cast<uintptr_t>(span) / sizeof(float)) & 3) {
    case 0: loadSpanChunks<0>(span, out); break;
    case 1: loadSpanChunks<1>(span, out); break;
    case 2: loadSpanChunks<2>(span, out); break;
    default: loadSpanChunks<3>(span, out); break;
    }
}

// accumulates shift sums for RUN rows across COLS neighboring columns, ALIGNED: the column height is a multiple of 4 (16-byte aligned columns)
template <int p, bool ALIGNED, int RUN, int DC0, int DC1, int NUM, int COLS = 1>
__device__ __forceinline__ void sumColumnRun(
    const float* __restrict__ input, const int c, const int r0, const int width, const int height, float (&sums)[NUM], const float center, const int validCols = COLS) {
    using L = MeShiftLayout<p>;
    constexpr int HALO = 8; // >= maxShift, a multiple of 4 for aligned float4 loads
    constexpr int WINDOW = RUN + (2 * HALO);
    static_assert(HALO >= L::maxShift, "the halo must cover the largest shift");
    // misaligned columns are read in whole 16-byte chunks, the vector loads need 3 more rows of the same column after the span (the last column ends the buffer)
    constexpr int chunkSlack = ALIGNED ? 0 : 3;
    const bool interiorRun = r0 >= L::pad && r0 + RUN <= height - L::pad && r0 + RUN + chunkSlack <= height;

    // skip border rows here because they are counted separately
    float a[COLS][RUN];
#pragma unroll
    for (int j = 0; j < COLS; j++) {
        const float* colA = input + (static_cast<size_t>(clamp(c + j, 0, width - 1)) * height);
        const float mask = j < validCols ? 1.0f : 0.0f;
        if (interiorRun) {
            float run[RUN];
            if constexpr (ALIGNED)
                loadSpanChunks<0>(colA + r0, run);
            else
                loadSpan(colA + r0, run);
#pragma unroll
            for (int t = 0; t < RUN; t++)
                a[j][t] = (run[t] - center) * mask;
        } else {
#pragma unroll
            for (int t = 0; t < RUN; t++) {
                const int r = r0 + t;
                a[j][t] = (r >= L::pad && r < height - L::pad) ? (colA[r] - center) * mask : 0.0f;
            }
        }
    }
    // reuse -center * columnSum between shifts, this saves one subtraction (per pixel)
    float start[COLS];
#pragma unroll
    for (int j = 0; j < COLS; j++) {
        float columnSum = 0.0f;
#pragma unroll
        for (int t = 0; t < RUN; t++)
            columnSum += a[j][t];
        start[j] = -center * columnSum;
        if constexpr (DC1 > L::maxShift)
            sums[L::firstOrderSlot - L::firstShift(DC0)] += columnSum;
    }

    const bool fastWindow = r0 - HALO >= 0 && r0 + RUN + HALO + chunkSlack <= height;
#pragma unroll
    for (int k = DC0; k < DC1 + COLS - 1; k++) {
        const float* colB = input + (static_cast<size_t>(clamp(c + k, 0, width - 1)) * height);
        float w[WINDOW];
        if (fastWindow) {
            if constexpr (ALIGNED)
                loadSpanChunks<0>(colB + r0 - HALO, w);
            else
                loadSpan(colB + r0 - HALO, w);
        } else {
#pragma unroll
            for (int v = 0; v < WINDOW; v++)
                w[v] = colB[clamp(r0 - HALO + v, 0, height - 1)];
        }
#pragma unroll
        for (int j = 0; j < COLS; j++) {
            const int dc = k - j;
            if (dc < DC0 || dc >= DC1)
                continue; // resolved at compile time
#pragma unroll
            for (int dr = (dc == 0 ? 0 : -L::maxShift); dr <= L::maxShift; dr++) {
                float sum = start[j];
#pragma unroll
                for (int t = 0; t < RUN; t++)
                    sum = fmaf(a[j][t], w[t + HALO + dr], sum);
                sums[L::shiftIndex(dr, dc) - L::firstShift(DC0)] += sum;
            }
        }
    }
}

// accumulates shift sums along a border row for columns in range
template <int p, int RUN, int DC0, int DC1, int NUM>
__device__ __forceinline__ void sumRowRun(const float* __restrict__ source, const int r, const int c0, const int width, const int height, float (&sums)[NUM], const float center) {
    using L = MeShiftLayout<p>;
    constexpr int WINDOW = RUN + (DC1 - 1 - DC0);
    const size_t columnStride = L::copyBorderRows ? 1 : height;
    const auto row = [&](const int imageRow) {
        const int clamped = clamp(imageRow, 0, height - 1);
        return L::copyBorderRows ? source + (static_cast<size_t>(L::borderCopyRow(clamped, height)) * width) : source + clamped;
    };
    const float* rowA = row(r);
    float a[RUN];
#pragma unroll
    for (int t = 0; t < RUN; t++) {
        const int c = c0 + t;
        a[t] = (c >= L::pad && c < width - L::pad) ? rowA[c * columnStride] - center : 0.0f;
    }
    float runSum = 0.0f;
#pragma unroll
    for (int t = 0; t < RUN; t++)
        runSum += a[t];
    const float start = -center * runSum;
    if constexpr (DC1 > L::maxShift)
        sums[L::firstOrderSlot - L::firstShift(DC0)] += runSum;
#pragma unroll
    for (int dr = -L::maxShift; dr <= L::maxShift; dr++) {
        const float* rowB = row(r + dr);
        float w[WINDOW];
#pragma unroll
        for (int v = 0; v < WINDOW; v++)
            w[v] = rowB[clamp(c0 + DC0 + v, 0, width - 1) * columnStride];
#pragma unroll
        for (int dc = DC0; dc < DC1; dc++) {
            if (dc == 0 && dr < 0)
                continue; // skip opposite shift already covered
            float sum = start;
#pragma unroll
            for (int t = 0; t < RUN; t++)
                sum = fmaf(a[t], w[t + dc - DC0], sum);
            sums[L::shiftIndex(dr, dc) - L::firstShift(DC0)] += sum;
        }
    }
}

// copies top and bottom border rows into a contiguous row-major buffer: slots [0, 3 * pad) hold the top image rows and slots
// [3 * pad, 6 * pad) the bottom ones (borderCopyRow maps an image row to its slot). For small images (height < 6 * pad) the two parts
// clamp source row inside image bounds
template <int p>
__global__ void me_copy_border_rows(const float* __restrict__ input, float* __restrict__ borderCopy, const int width, const int height) {
    using L = MeShiftLayout<p>;
    const int total = L::borderCopyRows * width;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const int row = i % L::borderCopyRows;
        const int col = i / L::borderCopyRows;
        const int imageRow = clamp(row < L::borderCopyRows / 2 ? row : height - L::borderCopyRows + row, 0, height - 1);
        borderCopy[(static_cast<size_t>(row) * width) + col] = input[(static_cast<size_t>(col) * height) + imageRow];
    }
}

template <int V>
using IntConstant = std::integral_constant<int, V>;

// dispatches the column shift range for the block's assigned group at compile time
template <int p, int G = 0, typename Work>
__device__ __forceinline__ void forColumnShiftGroup(const int group, Work&& work) {
    using L = MeShiftLayout<p>;
    if constexpr (G + 1 == L::shiftGroups)
        work(IntConstant<L::groupFirstDc(G)>{}, IntConstant<L::groupFirstDc(G + 1)>{});
    else if (group == G)
        work(IntConstant<L::groupFirstDc(G)>{}, IntConstant<L::groupFirstDc(G + 1)>{});
    else
        forColumnShiftGroup<p, G + 1>(group, work);
}

// single-launch kernel computing all inner and border shift sums. Separate kernels for aligned and misaligned columns (see sumColumnRun): the
// misaligned loads would cost the aligned kernel registers
template <int p, bool ALIGNED>
__global__ void __launch_bounds__(256, 2) me_shift_sums(const float* __restrict__ input, const float* __restrict__ borderRowsCopy, uint64_t* __restrict__ shiftSums, const int width, const int height,
    const int interiorBlocks, const int borderBlocksPerLine) {
    using L = MeShiftLayout<p>;
    constexpr int RUN = L::interiorRun;
    constexpr int G = L::shiftGroups;
    __shared__ float warpSums[8 * L::numSlots];
    const float center = centerValue(input, width, height);
    if (blockIdx.x == 0 && threadIdx.x == 0)
        shiftSums[L::centerSlot] = static_cast<uint64_t>(center);

    const bool isBorder = blockIdx.x >= interiorBlocks;
    const int localBlock = isBorder ? blockIdx.x - interiorBlocks : blockIdx.x;
    const int group = localBlock % G;
    const int groupBlock = localBlock / G;
    forColumnShiftGroup<p>(group, [&](auto dc0, auto dc1) {
        constexpr int DC0 = decltype(dc0)::value;
        constexpr int DC1 = decltype(dc1)::value;
        constexpr int SHIFT0 = L::firstShift(DC0);
        constexpr int NUM = L::shiftEnd(DC1) - SHIFT0;
        float sums[NUM];
#pragma unroll
        for (int i = 0; i < NUM; i++)
            sums[i] = 0.0f;
        if (!isBorder) {
            const int runsPerColumn = (height + RUN - 1) / RUN;
            const int interiorColumns = width - (2 * L::pad);
            constexpr int COLS = L::interiorCols;
            const int totalTasks = runsPerColumn * ((interiorColumns + COLS - 1) / COLS);
            const int stride = (interiorBlocks / G) * blockDim.x;
            for (int task = groupBlock * blockDim.x + threadIdx.x; task < totalTasks; task += stride) {
                const int c = COLS * (task / runsPerColumn);
                sumColumnRun<p, ALIGNED, RUN, DC0, DC1, NUM, COLS>(input, L::pad + c, (task % runsPerColumn) * RUN, width, height, sums, center, min(COLS, interiorColumns - c));
            }
            reduceShiftSums<p, NUM>(sums, shiftSums + SHIFT0, 1, warpSums);
        } else {
            const int line = groupBlock / borderBlocksPerLine;
            const int lineBlock = groupBlock % borderBlocksPerLine;
            const bool isBorderRow = line < L::borderSize;
            const int border = isBorderRow ? line : line - L::borderSize;
            const int fixedCoord = L::borderToCoord(border, isBorderRow ? height : width);
            const int runs = ((isBorderRow ? width : height) + RUN - 1) / RUN;
            for (int run = lineBlock * blockDim.x + threadIdx.x; run < runs; run += borderBlocksPerLine * blockDim.x) {
                if (isBorderRow)
                    sumRowRun<p, RUN, DC0, DC1>(L::copyBorderRows ? borderRowsCopy : input, fixedCoord, run * RUN, width, height, sums, center);
                else
                    sumColumnRun<p, ALIGNED, RUN, DC0, DC1>(input, fixedCoord, run * RUN, width, height, sums, center);
            }
            uint64_t* output = shiftSums + (isBorderRow ? L::borderRowsOffset : L::borderColsOffset) + (SHIFT0 * L::borderSize) + border;
            reduceShiftSums<p, NUM>(sums, output, L::borderSize, warpSums);
        }
    });
}

// rowLo and colLo include the border padding
template <int p>
__device__ __forceinline__ uint64_t firstOrderSum(
    const float* __restrict__ input, const uint64_t* __restrict__ shiftSums, const int rowLo, const int colLo, const int width, const int height, const float center) {
    using L = MeShiftLayout<p>;
    uint64_t fixedSum = shiftSums[L::firstOrderSlot];
#pragma unroll
    for (int i = 0; i < 2 * L::pad; i++)
        fixedSum += shiftSums[L::borderRowsOffset + (L::firstOrderSlot * L::borderSize) + rowLo + i] + shiftSums[L::borderColsOffset + (L::firstOrderSlot * L::borderSize) + colLo + i];
    float corners = 0.0f;
#pragma unroll
    for (int i = 0; i < 2 * L::pad; i++) {
        const int r = L::borderToCoord(rowLo + i, height);
#pragma unroll
        for (int j = 0; j < 2 * L::pad; j++)
            corners += clampedPixel(input, r, L::borderToCoord(colLo + j, width), width, height) - center;
    }
    return fixedSum + toFixed<p>(corners);
}

// builds one entry of the solver system from inner shift sums, borders, and corners
template <int p>
__device__ uint64_t buildSystemEntry(const float* __restrict__ input, const uint64_t* __restrict__ shiftSums, const int entry, const int width, const int height, const float center) {
    using L = MeShiftLayout<p>;
    constexpr int N = L::windowSize - 1;
    constexpr int RxSize = (N * (N + 1)) / 2;
    // maps solver variable to window pixel index
    auto toWindow = [](const int k) {
        const int e = coefficientIndex<p>(k);
        return e + (e >= L::windowCenter);
    };
    int wa, wb;
    if (entry < RxSize) {
        const int2 coords = packedToRowCol(entry);
        wa = toWindow(coords.x);
        wb = toWindow(coords.y);
    } else {
        wa = toWindow(entry - RxSize);
        wb = L::windowCenter;
    }
    // map window coordinates to shift offset, swapping direction if needed
    int baseRow = (wa % p) - L::pad, baseCol = (wa / p) - L::pad;
    int dr = (wb % p) - (wa % p), dc = (wb / p) - (wa / p);
    if (dc < 0 || (dc == 0 && dr < 0)) {
        baseRow += dr;
        baseCol += dc;
        dr = -dr;
        dc = -dc;
    }
    const int shift = L::shiftIndex(dr, dc);
    // accumulate border sums across the contiguous window range
    const int rowLo = baseRow + L::pad;
    const int colLo = baseCol + L::pad;
    uint64_t fixedSum = shiftSums[shift];
#pragma unroll
    for (int i = 0; i < 2 * L::pad; i++)
        fixedSum += shiftSums[L::borderRowsOffset + (shift * L::borderSize) + rowLo + i] + shiftSums[L::borderColsOffset + (shift * L::borderSize) + colLo + i];
    float corners = 0.0f;
#pragma unroll
    for (int i = 0; i < 2 * L::pad; i++) {
        const int r = L::borderToCoord(rowLo + i, height);
#pragma unroll
        for (int j = 0; j < 2 * L::pad; j++) {
            const int c = L::borderToCoord(colLo + j, width);
            corners += (clampedPixel(input, r, c, width, height) - center) * (clampedPixel(input, r + dr, c + dc, width, height) - center);
        }
    }
    // undo centering here because the solver needs products of the original pixels
    const uint64_t m = static_cast<uint64_t>(center);
    const uint64_t first = firstOrderSum<p>(input, shiftSums, rowLo, colLo, width, height, center) + firstOrderSum<p>(input, shiftSums, rowLo + dr, colLo + dc, width, height, center);
    return fixedSum + toFixed<p>(corners) + (m * first) + (static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * m * m * static_cast<uint64_t>(L::fixedScale));
}

// blocked Cholesky solver in float-float arithmetic using panel updates
// panels factor 8 columns at a time with warp shuffles, followed by a trailing submatrix update
template <int N>
struct CholeskyLayout {
    static constexpr int NB = 8;
    static_assert(N % NB == 0, "N = p^2 - 1 is a multiple of 8 for odd p");
    static constexpr int packedSize = (N * (N + 1)) / 2;
    // rows below the diagonal block assigned per warp
    static constexpr int panelRowsPerWarp = 32 - NB;
    // dense panel buffer for trailing submatrix update
    static constexpr int panelStride = (2 * NB) + 4;
    static constexpr int panelSize = (N - NB) * panelStride;
    // packed index for lower triangular element (r >= c)
    __device__ static __forceinline__ int idx(const int r, const int c) { return ((r * (r + 1)) / 2) + c; }
};

// factors an 8-column panel and updates the right-hand side using warp shuffles
template <int N>
__device__ __forceinline__ void choleskyPanel(FloatFloat* __restrict__ sA, FloatFloat* __restrict__ sB, FloatFloat* __restrict__ sInv, float* __restrict__ sPanel, const int k0, int& sAbort) {
    using C = CholeskyLayout<N>;
    constexpr int NB = C::NB;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const bool diagonal = lane < NB;
    const int row = diagonal ? k0 + lane : k0 + NB + (warp * C::panelRowsPerWarp) + (lane - NB);
    const bool active = warp * C::panelRowsPerWarp < max(N - k0 - NB, 1);
    const bool valid = active && row < N;

    FloatFloat a[NB];
    FloatFloat b = valid ? sB[row] : FloatFloat(0.0f);
#pragma unroll
    for (int j = 0; j < NB; j++)
        a[j] = valid && (!diagonal || j <= lane) ? sA[C::idx(row, k0 + j)] : FloatFloat(0.0f);
    // all active warps must read the diagonal rows before warp 0 overwrites them
    if (N - k0 - NB > C::panelRowsPerWarp)
        __syncthreads();
    if (!active)
        return;

    bool positiveDefinite = true;
    FloatFloat pivot = shfl(a[0], 0);
#pragma unroll
    for (int k = 0; k < NB; k++) {
        positiveDefinite &= pivot.hi > 1e-3f; // check positive definiteness threshold
        const FloatFloat inv = rsqrt(pivot);
        const FloatFloat l = a[k] * inv; // scale panel entries by inverse pivot square root
        // compute next pivot along the critical path
        if (k + 1 < NB)
            pivot = shfl(fnma(l, l, a[k + 1]), k + 1);
        const FloatFloat y = shfl(b, k) * inv;
        // update panel rows using warp shuffles without branching
#pragma unroll
        for (int j = k + 1; j < NB; j++)
            a[j] = fnma(l, shfl(l, j), a[j]);
        a[k] = l;
        const FloatFloat updatedB = fnma(l, y, b);
        b = lane == k ? y : (!diagonal || lane > k ? updatedB : b);
        if (warp == 0 && lane == k)
            sInv[k0 + k] = inv;
    }

    if (valid && (warp == 0 || !diagonal)) {
#pragma unroll
        for (int j = 0; j < NB; j++)
            if (!diagonal || j <= lane)
                sA[C::idx(row, k0 + j)] = a[j];
        sB[row] = b;
        if (!diagonal) {
            float* panelRow = sPanel + ((row - k0 - NB) * C::panelStride);
#pragma unroll
            for (int j = 0; j < NB; j++) {
                panelRow[j] = a[j].hi;
                panelRow[NB + j] = a[j].lo;
            }
        }
    }
    if (warp == 0 && lane == 0 && !positiveDefinite)
        sAbort = 1;
}

// updates trailing submatrix A22 -= L21 * L21^T
template <int N, int BLOCK>
__device__ __forceinline__ void choleskyTrailingUpdate(FloatFloat* __restrict__ sA, const float* __restrict__ sPanel, const int k0) {
    using C = CholeskyLayout<N>;
    constexpr int NB = C::NB;
    const int first = k0 + NB;
    const int rows = N - first;
    const int trailing = (rows * (rows + 1)) / 2;
    for (int e = threadIdx.x; e < trailing; e += BLOCK) {
        const int2 coords = packedToRowCol(e);
        float pi[2 * NB], pj[2 * NB];
#pragma unroll
        for (int v = 0; v < (2 * NB) / 4; v++) {
            reinterpret_cast<float4*>(pi)[v] = reinterpret_cast<const float4*>(sPanel + (coords.x * C::panelStride))[v];
            reinterpret_cast<float4*>(pj)[v] = reinterpret_cast<const float4*>(sPanel + (coords.y * C::panelStride))[v];
        }
        const int index = C::idx(first + coords.x, first + coords.y);
        // accumulate low parts first and normalize once at the end
        const FloatFloat acc = sA[index];
        float hi = acc.hi, lo = acc.lo;
#pragma unroll
        for (int m = 0; m < NB; m++) {
            const float ph = __fmul_rn(pi[m], pj[m]); // fmul_rn on purpose
            const float pl = fmaf(pi[m], pj[NB + m], fmaf(pi[NB + m], pj[m], fmaf(pi[m], pj[m], -ph)));
            const FloatFloat sum = FloatFloat::twoSum(hi, -ph);
            hi = sum.hi;
            lo += sum.lo - pl;
        }
        sA[index] = FloatFloat::quickTwoSum(hi, lo);
    }
}

// backward substitution L^T * x = y within a single warp using shuffles
template <int p>
__device__ __forceinline__ void choleskyBackSubstitution(const FloatFloat* __restrict__ sA, const FloatFloat* __restrict__ sB, const FloatFloat* __restrict__ sInv, float* __restrict__ X) {
    constexpr int N = (p * p) - 1;
    constexpr int SLOTS = (N + 31) / 32;
    using C = CholeskyLayout<N>;
    const int lane = threadIdx.x & 31;
    FloatFloat y[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; s++)
        y[s] = lane + (32 * s) < N ? sB[lane + (32 * s)] : FloatFloat(0.0f);
#pragma unroll
    for (int s = SLOTS - 1; s >= 0; s--) {
        for (int k = min(N, 32 * (s + 1)) - 1; k >= 32 * s; k--) {
            const FloatFloat x = shfl(y[s], k - (32 * s)) * sInv[k];
            if (lane == k - (32 * s))
                y[s] = x;
#pragma unroll
            for (int t = 0; t <= s; t++) {
                const int i = lane + (32 * t);
                const FloatFloat updated = fnma(sA[C::idx(k, min(i, k))], x, y[t]);
                y[t] = i < k ? updated : y[t];
            }
        }
    }
#pragma unroll
    for (int s = 0; s < SLOTS; s++)
        if (lane + (32 * s) < N)
            X[coefficientIndex<p>(lane + (32 * s))] = static_cast<float>(y[s]);
}

// assembles the solver matrix entries in parallel across grid blocks
template <int p>
__global__ void me_build_system(const float* __restrict__ input, const uint64_t* __restrict__ shiftSums, uint64_t* __restrict__ system, const int width, const int height) {
    constexpr int N = (p * p) - 1;
    const int entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry < ((N * (N + 1)) / 2) + N)
        system[entry] = buildSystemEntry<p>(input, shiftSums, entry, width, height, static_cast<float>(shiftSums[MeShiftLayout<p>::centerSlot]));
}

// solves Rx * x = rx using blocked Cholesky decomposition in shared memory
template <int p, int BLOCK>
__global__ void __launch_bounds__(BLOCK)
    me_solve_system(const uint64_t* __restrict__ system, uint64_t* __restrict__ shiftSums, uint64_t* __restrict__ embedSums, float* __restrict__ X, int* __restrict__ stopFlag) {
    constexpr int N = (p * p) - 1;
    using C = CholeskyLayout<N>;
    static_assert(BLOCK >= 32 * ((N - C::NB + C::panelRowsPerWarp - 1) / C::panelRowsPerWarp), "not enough warps for the first panel");
    // packed Rx followed by rx vector
    constexpr int systemSize = C::packedSize + N;
    __shared__ FloatFloat sSystem[systemSize];
    FloatFloat* sA = sSystem;
    FloatFloat* sB = sSystem + C::packedSize;
    __shared__ FloatFloat sInv[N];
    __shared__ __align__(16) float sPanel[C::panelSize > 0 ? C::panelSize : 1];
    __shared__ int sAbort;
    // load all system values into registers before converting
    constexpr int loadsPerThread = (systemSize + BLOCK - 1) / BLOCK;
    uint64_t values[loadsPerThread];
#pragma unroll
    for (int i = 0; i < loadsPerThread; i++)
        values[i] = (i * BLOCK) + threadIdx.x < systemSize ? system[(i * BLOCK) + threadIdx.x] : 0;
#pragma unroll
    for (int i = 0; i < loadsPerThread; i++)
        if ((i * BLOCK) + threadIdx.x < systemSize)
            sSystem[(i * BLOCK) + threadIdx.x] = FloatFloat::fromUint64(values[i]);
    for (int i = threadIdx.x; i < MeShiftLayout<p>::shiftSumsSize; i += BLOCK)
        shiftSums[i] = 0;
    if (threadIdx.x < 2)
        embedSums[threadIdx.x] = 0;
    if (threadIdx.x == 0)
        sAbort = 0;
    __syncthreads();

    for (int k0 = 0; k0 < N; k0 += C::NB) {
        // all warps must enter because the barrier waits for the whole block
        choleskyPanel<N>(sA, sB, sInv, sPanel, k0, sAbort);
        __syncthreads();
        if (sAbort) { // exit early if matrix is not positive definite
            if (threadIdx.x == 0)
                *stopFlag = 1;
            return;
        }
        if (k0 + C::NB < N) {
            choleskyTrailingUpdate<N, BLOCK>(sA, sPanel, k0);
            __syncthreads();
        }
    }
    if (threadIdx.x < 32) {
        choleskyBackSubstitution<p>(sA, sB, sInv, X);
        if (threadIdx.x == 0)
            *stopFlag = 0;
    }
}

// computes embedding strength and checks whether the image is flat: sumSq[0] = sum(u^2) (fixed point), sumSq[1] = max|e| (float bits)
__device__ __forceinline__ float embedStrength(const uint64_t* __restrict__ sumSq, const float strengthNumerator) {
    const float uSumSquared = toUnscaledFloat(sumSq[0]);
    const float normFactor = 1.0f / ((__uint_as_float(static_cast<unsigned int>(sumSq[1])) + 1.0e-6f) * kMeMaskPrescale);
    const float normalizedSumSquared = uSumSquared * (normFactor * normFactor);
    return normalizedSumSquared > 1e-3f ? strengthNumerator * rsqrtf(uSumSquared) : 0.0f;
}

// slot 2 marks a skipped image and slot 3 counts skipped frames
__device__ __forceinline__ void recordStrength(uint64_t* __restrict__ sumSq, const float strength) {
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0) {
        sumSq[2] = strength == 0.0f;
        sumSq[3] += strength == 0.0f;
    }
}

// rounds and clamps a floating point value to an 8-bit pixel
__device__ __forceinline__ uint8_t toPixel(const float value) { return static_cast<uint8_t>(clamp(value + 0.5f, 0.0f, 255.0f)); }

// loads 4 consecutive pixels as float4
__device__ __forceinline__ float4 loadPixels4(const uint8_t* __restrict__ input, const int vectorIndex) {
    const uchar4 bytes = reinterpret_cast<const uchar4*>(input)[vectorIndex];
    return make_float4(bytes.x, bytes.y, bytes.z, bytes.w);
}
__device__ __forceinline__ float4 loadPixels4(const float* __restrict__ input, const int vectorIndex) { return reinterpret_cast<const float4*>(input)[vectorIndex]; }

// adds watermark to image channels: output = input + strength * u
template <typename T>
__global__ void apply_watermark_fused(const T* __restrict__ input, const __half* __restrict__ u, uint64_t* __restrict__ sumSq, uint8_t* __restrict__ output, const float strengthNumerator,
    const int planeElements, const int numChannels) {
    const float strength = embedStrength(sumSq, strengthNumerator);
    recordStrength(sumSq, strength);
    const int stride = blockDim.x * gridDim.x;
    const int first = blockIdx.x * blockDim.x + threadIdx.x;
    const int planeVectors = planeElements / 4;
    if (planeElements % 4 == 0) {
        for (int v = first; v < planeVectors; v += stride) {
            const float4 uv = toFloat4(reinterpret_cast<const Half4*>(u)[v]);
            const float4 us = make_float4(uv.x * strength, uv.y * strength, uv.z * strength, uv.w * strength);
            for (int c = 0; c < numChannels; c++) {
                const int vectorIndex = v + c * planeVectors;
                const float4 in = loadPixels4(input, vectorIndex);
                reinterpret_cast<uchar4*>(output)[vectorIndex] = make_uchar4(toPixel(in.x + us.x), toPixel(in.y + us.y), toPixel(in.z + us.z), toPixel(in.w + us.w));
            }
        }
    } else {
        // only the first plane starts 4-pixel aligned, the next ones are written per pixel
        for (int v = first; v < planeVectors; v += stride) {
            const float4 uv = toFloat4(reinterpret_cast<const Half4*>(u)[v]);
            const float us[4] = {uv.x * strength, uv.y * strength, uv.z * strength, uv.w * strength};
            const float4 in = loadPixels4(input, v);
            reinterpret_cast<uchar4*>(output)[v] = make_uchar4(toPixel(in.x + us[0]), toPixel(in.y + us[1]), toPixel(in.z + us[2]), toPixel(in.w + us[3]));
            for (int c = 1; c < numChannels; c++) {
                const int pixelIdx = 4 * v + c * planeElements;
#pragma unroll
                for (int i = 0; i < 4; i++)
                    output[pixelIdx + i] = toPixel(static_cast<float>(input[pixelIdx + i]) + us[i]);
            }
        }
    }
    for (int i = planeVectors * 4 + first; i < planeElements; i += stride) {
        const float us = __half2float(u[i]) * strength;
        for (int c = 0; c < numChannels; c++) {
            const int pixelIdx = i + c * planeElements;
            output[pixelIdx] = toPixel(static_cast<float>(input[pixelIdx]) + us);
        }
    }
}

// grayscale embedding transposing column-major input to row-major output via shared memory
__global__ void apply_watermark_row_major(
    const float* __restrict__ input, const __half* __restrict__ u, uint64_t* __restrict__ sumSq, uint8_t* __restrict__ output, const float strengthNumerator, const int width, const int height);
