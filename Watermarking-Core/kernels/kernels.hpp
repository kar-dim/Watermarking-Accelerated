#pragma once
#include <string>

/*!
 *  \brief  OpenCL kernel source code for ME prediction, shift matrix assembly, and watermark embedding
 *  \author Dimitris Karatzas
 */

inline const std::string kernels = R"CLC(

#define PAD                 (WINDOW_SIZE / 2)
#define NEIGHB_SIZE         ((WINDOW_SIZE * WINDOW_SIZE) - 1)
#define WINDOW_CENTER       ((WINDOW_SIZE * WINDOW_SIZE) / 2)

#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable

#define WM_INLINE static inline __attribute__((always_inline))

#if !defined(WM_DISABLE_SUBGROUPS) && !defined(WM_WORK_GROUP_REDUCTIONS)
#if defined(WM_INTEL_SUBGROUPS)
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#define WM_USE_SUBGROUPS 1
#elif defined(WM_KHR_SUBGROUPS)
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#define WM_USE_SUBGROUPS 1
#elif defined(__opencl_c_subgroups)
#define WM_USE_SUBGROUPS 1
#endif
#endif

// work-group reduction macros for sum and maximum
#if defined(WM_WORK_GROUP_REDUCTIONS)
#define REDUCTION_SCRATCH_STRIDE 1
#define REDUCE_SUM(TID, START_OFFSET, ARR, VALUE)                    \
    do {                                                             \
        const float _groupValue = work_group_reduce_add(VALUE);      \
        if ((TID) == 0)                                              \
            (ARR)[0] = _groupValue;                                  \
    } while (0)

#define REDUCE_MAX(TID, START_OFFSET, ARR, VALUE)                    \
    do {                                                             \
        const float _groupValue = work_group_reduce_max(VALUE);      \
        if ((TID) == 0)                                              \
            (ARR)[0] = _groupValue;                                  \
    } while (0)

#elif defined(WM_USE_SUBGROUPS)
#define REDUCTION_SCRATCH_STRIDE get_num_sub_groups()
#define REDUCE_SUM(TID, START_OFFSET, ARR, VALUE)                               \
    do {                                                                        \
        const float _subgroupValue = sub_group_reduce_add(VALUE);               \
        if (get_sub_group_local_id() == 0)                                      \
            (ARR)[get_sub_group_id()] = _subgroupValue;                         \
        barrier(CLK_LOCAL_MEM_FENCE);                                           \
        if ((TID) == 0) {                                                       \
            float _groupValue = 0.0f;                                           \
            for (uint _group = 0; _group < get_num_sub_groups(); ++_group)      \
                _groupValue += (ARR)[_group];                                   \
            (ARR)[0] = _groupValue;                                             \
        }                                                                       \
    } while (0)

#define REDUCE_MAX(TID, START_OFFSET, ARR, VALUE)                               \
    do {                                                                        \
        const float _subgroupValue = sub_group_reduce_max(VALUE);               \
        if (get_sub_group_local_id() == 0)                                      \
            (ARR)[get_sub_group_id()] = _subgroupValue;                         \
        barrier(CLK_LOCAL_MEM_FENCE);                                           \
        if ((TID) == 0) {                                                       \
            float _groupValue = 0.0f;                                           \
            for (uint _group = 0; _group < get_num_sub_groups(); ++_group)      \
                _groupValue = fmax(_groupValue, (ARR)[_group]);                 \
            (ARR)[0] = _groupValue;                                             \
        }                                                                       \
    } while (0)

#else
#define REDUCTION_SCRATCH_STRIDE \
    (get_local_size(0) * get_local_size(1) * get_local_size(2))
#define REDUCE_SUM(TID, START_OFFSET, ARR, VALUE)                       \
    do {                                                                \
        (ARR)[(TID)] = (VALUE);                                         \
        barrier(CLK_LOCAL_MEM_FENCE);                                   \
        for (int _s = (START_OFFSET); _s > 0; _s >>= 1) {               \
            if ((TID) < _s) ARR[(TID)] += ARR[(TID) + _s];              \
            barrier(CLK_LOCAL_MEM_FENCE);                               \
        }                                                               \
    } while (0)

#define REDUCE_MAX(TID, START_OFFSET, ARR, VALUE)                       \
    do {                                                                \
        (ARR)[(TID)] = (VALUE);                                         \
        barrier(CLK_LOCAL_MEM_FENCE);                                   \
        for (int _s = (START_OFFSET); _s > 0; _s >>= 1) {               \
            if ((TID) < _s) ARR[(TID)] = fmax(ARR[(TID)], ARR[(TID) + _s]); \
            barrier(CLK_LOCAL_MEM_FENCE);                               \
        }                                                               \
    } while (0)

#endif

// deterministic reduction order, subgroup partials combined via explicit tree
#if defined(WM_USE_SUBGROUPS)
#define REDUCE_SUM_3(TID, START_OFFSET, ARR1, ARR2, ARR3, VALUE1, VALUE2, VALUE3) \
    do {                                                                        \
        const float _subgroupValue1 = sub_group_reduce_add(VALUE1);             \
        const float _subgroupValue2 = sub_group_reduce_add(VALUE2);             \
        const float _subgroupValue3 = sub_group_reduce_add(VALUE3);             \
        if (get_sub_group_local_id() == 0) {                                    \
            const uint _subgroup = get_sub_group_id();                          \
            (ARR1)[_subgroup] = _subgroupValue1;                                \
            (ARR2)[_subgroup] = _subgroupValue2;                                \
            (ARR3)[_subgroup] = _subgroupValue3;                                \
        }                                                                       \
        barrier(CLK_LOCAL_MEM_FENCE);                                           \
        if ((TID) == 0) {                                                       \
            float _groupValue1 = 0.0f;                                          \
            float _groupValue2 = 0.0f;                                          \
            float _groupValue3 = 0.0f;                                          \
            for (uint _group = 0; _group < get_num_sub_groups(); ++_group) {    \
                _groupValue1 += (ARR1)[_group];                                 \
                _groupValue2 += (ARR2)[_group];                                 \
                _groupValue3 += (ARR3)[_group];                                 \
            }                                                                   \
            (ARR1)[0] = _groupValue1;                                           \
            (ARR2)[0] = _groupValue2;                                           \
            (ARR3)[0] = _groupValue3;                                           \
        }                                                                       \
    } while (0)
#else
#define REDUCE_SUM_3(TID, START_OFFSET, ARR1, ARR2, ARR3, VALUE1, VALUE2, VALUE3) \
    do {                                                                \
        (ARR1)[(TID)] = (VALUE1);                                       \
        (ARR2)[(TID)] = (VALUE2);                                       \
        (ARR3)[(TID)] = (VALUE3);                                       \
        barrier(CLK_LOCAL_MEM_FENCE);                                   \
        for (int _s = (START_OFFSET); _s > 0; _s >>= 1) {               \
            if ((TID) < _s) {                                           \
                ARR1[(TID)] += ARR1[(TID) + _s];                        \
                ARR2[(TID)] += ARR2[(TID) + _s];                        \
                ARR3[(TID)] += ARR3[(TID) + _s];                        \
            }                                                           \
            barrier(CLK_LOCAL_MEM_FENCE);                               \
        }                                                               \
    } while (0)
#endif

WM_INLINE ulong toScaledUlong(const float value) { return (ulong)(value * 1000000000.0f); }
WM_INLINE float toUnscaledFloat(const ulong value) { return (float)(value) * 1.0e-9f; }
#define ME_MASK_PRESCALE (1.0f / 255.0f)

)CLC"
                                   R"CLC(

// rounds to the nearest half value (toHalfBits, halfKernels), the conversion back is exact
WM_INLINE float roundToHalf(const float value) {
    const ushort bits = toHalfBits(value);
    return vload_half(0, (__private const half*)&bits);
}

// prediction error tile where each work-item processes 4 rows by 2 columns
// reuses loaded window columns across outputs while keeping coefficients in registers
#define ET_ROWS             4
#define ET_COLS             2
#define ET_TILE_FAST        (32 * ET_ROWS)
#define ET_TILE_SLOW        ((WG_SIZE / 32) * ET_COLS)
// per-item column window padded to float4 alignment
#define ET_WINDOW_FAST      (((ET_ROWS + (2 * PAD) + 3) / 4) * 4)
// local memory tile covering padded windows across all work-items
#define ET_SH_FAST          (ET_TILE_FAST - ET_ROWS + ET_WINDOW_FAST)
#define ET_SH_SLOW          (ET_TILE_SLOW + (2 * PAD))
#define ET_SH_SIZE          (ET_SH_SLOW * ET_SH_FAST)
#define ET_FILL_ITERATIONS  ((ET_SH_SIZE + WG_SIZE - 1) / WG_SIZE)
#define ET_OUTPUTS          (ET_ROWS * ET_COLS)

// fills local memory tile with image region using clamped edges
// loads all values into registers before writing to local memory
WM_INLINE void fillErrorTile(const __global float* restrict input, __local float* restrict region, const int tileSlow0, const int tileFast0, const int width, const int height)
{
    const int lid = get_local_id(0);
    float values[ET_FILL_ITERATIONS];
    #pragma unroll
    for (int it = 0; it < ET_FILL_ITERATIONS; it++) {
        const int i = lid + (it * WG_SIZE);
        if (i < ET_SH_SIZE) {
            const int r = i % ET_SH_FAST;
            const int c = i / ET_SH_FAST;
            values[it] = input[(clamp(tileSlow0 - PAD + c, 0, width - 1) * height) + clamp(tileFast0 - PAD + r, 0, height - 1)];
        }
    }
    #pragma unroll
    for (int it = 0; it < ET_FILL_ITERATIONS; it++) {
        const int i = lid + (it * WG_SIZE);
        if (i < ET_SH_SIZE)
            region[i] = values[it];
    }
}

// loads prediction coefficients into registers using float4 loads
WM_INLINE void loadCoefficients(const __global float* restrict coeffs, float* restrict coef) {
    #pragma unroll
    for (int v = 0; v < NEIGHB_SIZE / 4; v++) {
        const float4 c = vload4(v, coeffs);
        coef[(4 * v) + 0] = c.x;
        coef[(4 * v) + 1] = c.y;
        coef[(4 * v) + 2] = c.z;
        coef[(4 * v) + 3] = c.w;
    }
}

// computes prediction errors for all outputs assigned to this work-item, stride: the rows of a region column
WM_INLINE void predictionErrorTile(__local const float* restrict region, const int stride, const float* restrict coef, const int slow0, const int fast0, float* restrict error) {
    float dot[ET_OUTPUTS];
    float pixel[ET_OUTPUTS];
    #pragma unroll
    for (int o = 0; o < ET_OUTPUTS; o++)
        dot[o] = 0.0f;
    #pragma unroll
    for (int wc = 0; wc < WINDOW_SIZE + ET_COLS - 1; wc++) {
        float window[ET_WINDOW_FAST];
        __local const float4* src = (__local const float4*)(region + ((slow0 + wc) * stride) + fast0);
        #pragma unroll
        for (int v = 0; v < ET_WINDOW_FAST / 4; v++) {
            const float4 value = src[v];
            window[(4 * v) + 0] = value.x;
            window[(4 * v) + 1] = value.y;
            window[(4 * v) + 2] = value.z;
            window[(4 * v) + 3] = value.w;
        }
        #pragma unroll
        for (int c = 0; c < ET_COLS; c++) {
            const int i = wc - c;
            if (i < 0 || i >= WINDOW_SIZE)
                continue;
            #pragma unroll
            for (int j = 0; j < WINDOW_SIZE; j++) {
                const int k = (i * WINDOW_SIZE) + j;
                if (k == WINDOW_CENTER) {
                    #pragma unroll
                    for (int r = 0; r < ET_ROWS; r++)
                        pixel[(c * ET_ROWS) + r] = window[r + j];
                    continue;
                }
                #pragma unroll
                for (int r = 0; r < ET_ROWS; r++)
                    dot[(c * ET_ROWS) + r] = fma(coef[k - (k > WINDOW_CENTER)], window[r + j], dot[(c * ET_ROWS) + r]);
            }
        }
    }
    #pragma unroll
    for (int o = 0; o < ET_OUTPUTS; o++)
        error[o] = pixel[o] - dot[o];
}

// loads 4 consecutive rows with one vector load when all are inside the column (vload_half4 needs only element alignment), scalar reads otherwise
WM_INLINE float4 loadRows4Half(const __global half* restrict input, const int x, const int y0, const int height) {
    const int idx = (x * height) + y0;
    if (y0 + 3 < height)
        return vload_half4(0, input + idx);
    return (float4)(y0 < height ? vload_half(idx, input) : 0.0f, y0 + 1 < height ? vload_half(idx + 1, input) : 0.0f, y0 + 2 < height ? vload_half(idx + 2, input) : 0.0f,
        y0 + 3 < height ? vload_half(idx + 3, input) : 0.0f);
}
WM_INLINE void storeRows4Half(__global half* restrict output, const int x, const int y0, const int height, const float4 value) {
    const int idx = (x * height) + y0;
    __global ushort* restrict bits = (__global ushort*)output;
    if (y0 + 3 < height) {
        vstore4((ushort4)(toHalfBits(value.x), toHalfBits(value.y), toHalfBits(value.z), toHalfBits(value.w)), 0, bits + idx);
        return;
    }
    if (y0 < height) bits[idx] = toHalfBits(value.x);
    if (y0 + 1 < height) bits[idx + 1] = toHalfBits(value.y);
    if (y0 + 2 < height) bits[idx + 2] = toHalfBits(value.z);
    if (y0 + 3 < height) bits[idx + 3] = toHalfBits(value.w);
}

// base coordinates for work-group and work-item outputs
#define ET_TILE_SLOW0 ((int)get_group_id(1) * ET_TILE_SLOW)
#define ET_TILE_FAST0 ((int)get_group_id(0) * ET_TILE_FAST)
#define ET_SLOW0 (((int)get_local_id(0) / 32) * ET_COLS)
#define ET_FAST0 (((int)get_local_id(0) % 32) * ET_ROWS)

)CLC"
                                   R"CLC(

// computes prediction error, creates u = (|e| / 255) * w, and tracks energy sums
__kernel __attribute__((reqd_work_group_size(WG_SIZE, 1, 1))) void me_error_sequence_u_sumsq_fused(__global const float* restrict input, __global const half* restrict w,
    __global half* restrict u, __global const float* restrict coeffs, volatile __global ulong* restrict globalSumSqMax, const int width, const int height,
    __global const int* restrict stopFlag, __local float* restrict reductionScratch)
{
    __local float4 regionStorage[ET_SH_SIZE / 4];
    __local float* region = (__local float*)regionStorage;
    float coef[NEIGHB_SIZE];
    fillErrorTile(input, region, ET_TILE_SLOW0, ET_TILE_FAST0, width, height);
    loadCoefficients(coeffs, coef);
    barrier(CLK_LOCAL_MEM_FENCE);

    float error[ET_OUTPUTS];
    #pragma unroll
    for (int o = 0; o < ET_OUTPUTS; o++)
        error[o] = 0.0f;
    if (!(*stopFlag)) // skip computation if system solve failed
        predictionErrorTile(region, ET_SH_FAST, coef, ET_SLOW0, ET_FAST0, error);
    // outputs outside image bounds contribute zero
    const int x0 = ET_TILE_SLOW0 + ET_SLOW0;
    const int y0 = ET_TILE_FAST0 + ET_FAST0;
    float threadSumSq = 0.0f;
    float threadMax = 0.0f;
    #pragma unroll
    for (int c = 0; c < ET_COLS; c++) {
        if (x0 + c >= width)
            continue;
        const float4 wv = loadRows4Half(w, x0 + c, y0, height);
        const float wr[4] = {wv.x, wv.y, wv.z, wv.w};
        float uv[4];
        #pragma unroll
        for (int r = 0; r < ET_ROWS; r++) {
            const float absError = y0 + r < height ? fabs(error[(c * ET_ROWS) + r]) : 0.0f;
            uv[r] = roundToHalf(absError * ME_MASK_PRESCALE * wr[r]);
            threadSumSq += uv[r] * uv[r];
            threadMax = fmax(threadMax, absError);
        }
        storeRows4Half(u, x0 + c, y0, height, (float4)(uv[0], uv[1], uv[2], uv[3]));
    }
    const int lid = get_local_id(0);
    REDUCE_SUM(lid, WG_SIZE / 2, reductionScratch, threadSumSq);
    // only work-item 0 can safely read the sum before the barrier
    const float groupSumSq = lid == 0 ? reductionScratch[0] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    REDUCE_MAX(lid, WG_SIZE / 2, reductionScratch, threadMax);
    if (lid == 0) {
        atom_add(globalSumSqMax, toScaledUlong(groupSumSq));
        // update global maximum with 32-bit atomic max on float bit patterns
        atomic_max((volatile __global uint*)(globalSumSqMax + 1), as_uint(reductionScratch[0]));
    }
}

)CLC"
                                   R"CLC(

// detection tile: DT_OWN patches per work-item side by side and a halo of whole patches around them, wider tiles lower the share of the halo
#define DT_TILE_SLOW            (DT_OWN * ET_TILE_SLOW)
#define DT_OWN_PATCHES          (DT_OWN * WG_SIZE)
#define DT_HALO_SLOW            (((PAD + ET_COLS - 1) / ET_COLS) * ET_COLS)
#define DT_HALO_FAST            (((PAD + ET_ROWS - 1) / ET_ROWS) * ET_ROWS)
#define DT_PATCHES_FAST         ((ET_TILE_FAST + (2 * DT_HALO_FAST)) / ET_ROWS)
#define DT_TILE_PATCHES_FAST    (ET_TILE_FAST / ET_ROWS)
#define DT_TILE_PATCHES_SLOW    (DT_TILE_SLOW / ET_COLS)
#define DT_SIDE_PATCHES_SLOW    (DT_HALO_SLOW / ET_COLS)
#define DT_SIDE_PATCHES         (2 * DT_SIDE_PATCHES_SLOW * DT_PATCHES_FAST)
#define DT_PATCHES              (DT_OWN_PATCHES + DT_SIDE_PATCHES + (2 * (DT_HALO_FAST / ET_ROWS) * DT_TILE_PATCHES_SLOW))
// image tile around the grown tile, windows of the patches start at multiples of 4 rows
#define DT_IMAGE_FAST           ((DT_PATCHES_FAST * ET_ROWS) - ET_ROWS + ET_WINDOW_FAST)
#define DT_IMAGE_SLOW           (DT_TILE_SLOW + (2 * DT_HALO_SLOW) + (2 * PAD))
#define DT_IMAGE_SIZE           (DT_IMAGE_SLOW * DT_IMAGE_FAST)
#define DT_FILL_ITERATIONS      ((DT_IMAGE_SIZE + WG_SIZE - 1) / WG_SIZE)
// |e| * w around the tile, rows start PAD before the tile (aligned windows for the tile's patches)
#define DT_MASKED_FAST          ET_SH_FAST
#define DT_MASKED_SLOW          (DT_TILE_SLOW + (2 * DT_HALO_SLOW))
#define DT_MASKED_SIZE          (DT_MASKED_SLOW * DT_MASKED_FAST)
// one local buffer holds the image tile, then |e| * w, then the reduction scratch: a smaller footprint keeps more work-groups resident
#define DT_TILE_SIZE            (DT_IMAGE_SIZE > DT_MASKED_SIZE ? DT_IMAGE_SIZE : DT_MASKED_SIZE)
#define DT_ROUNDS               ((DT_PATCHES + WG_SIZE - 1) / WG_SIZE)

// fills the local memory image tile with clamped edges, slow0 and fast0: the image position of its first element
WM_INLINE void fillDetectTile(const __global float* restrict input, __local float* restrict image, const int slow0, const int fast0, const int width, const int height)
{
    const int lid = get_local_id(0);
    float values[DT_FILL_ITERATIONS];
    #pragma unroll
    for (int it = 0; it < DT_FILL_ITERATIONS; it++) {
        const int i = lid + (it * WG_SIZE);
        if (i < DT_IMAGE_SIZE)
            values[it] = input[(clamp(slow0 + (i / DT_IMAGE_FAST), 0, width - 1) * height) + clamp(fast0 + (i % DT_IMAGE_FAST), 0, height - 1)];
    }
    #pragma unroll
    for (int it = 0; it < DT_FILL_ITERATIONS; it++) {
        const int i = lid + (it * WG_SIZE);
        if (i < DT_IMAGE_SIZE)
            image[i] = values[it];
    }
}

// patch on the grown tile: the work-items' own tile patches first, then the patches around the tile
WM_INLINE int2 detectPatchPosition(const int patch) {
    if (patch < DT_OWN_PATCHES)
        return (int2)(DT_SIDE_PATCHES_SLOW + (patch / DT_TILE_PATCHES_FAST), (DT_HALO_FAST / ET_ROWS) + (patch % DT_TILE_PATCHES_FAST));
    const int halo = patch - DT_OWN_PATCHES;
    if (halo < DT_SIDE_PATCHES) {
        const int side = halo / DT_PATCHES_FAST;
        return (int2)(side < DT_SIDE_PATCHES_SLOW ? side : side + DT_TILE_PATCHES_SLOW, halo % DT_PATCHES_FAST);
    }
    const int above = halo - DT_SIDE_PATCHES;
    const int row = above / DT_TILE_PATCHES_SLOW;
    return (int2)(DT_SIDE_PATCHES_SLOW + (above % DT_TILE_PATCHES_SLOW), row < DT_HALO_FAST / ET_ROWS ? row : row + DT_TILE_PATCHES_FAST);
}

// |e| * w of a patch at y0, the image row of its first output. Zero outside the image, replaced later by the nearest image pixel
WM_INLINE void maskPatch(__global const half* restrict w, const float* restrict e, const int x0, const int y0, const int width, const int height, float* restrict masked) {
    #pragma unroll
    for (int c = 0; c < ET_COLS; c++) {
        const float4 wv = (x0 + c >= 0 && x0 + c < width && y0 >= 0) ? loadRows4Half(w, x0 + c, y0, height) : (float4)(0.0f);
        const float wr[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int r = 0; r < ET_ROWS; r++)
            masked[(c * ET_ROWS) + r] = fabs(e[(c * ET_ROWS) + r]) * wr[r];
    }
}

// detection in one kernel: the prediction error e of the image is computed on the tile and a halo around it, then the prediction error of
// |e| * w (not divided by max|e|: the correlation does not depend on the scale) and the correlation sums. e never leaves the work-group
__kernel __attribute__((reqd_work_group_size(WG_SIZE, 1, 1))) void detect_correlation_fused(__global const float* restrict input, __global const half* restrict w,
    __global const float* restrict coeffs, __global float* restrict partialDots, __global float* restrict partialNormU, __global float* restrict partialNormZ,
    const int width, const int height, __global const int* restrict stopFlag)
{
    __local float4 tileStorage[DT_TILE_SIZE / 4];
    __local float* tile = (__local float*)tileStorage;
    float coef[NEIGHB_SIZE];
    const int lid = get_local_id(0);
    const int tileSlow0 = (int)get_group_id(1) * DT_TILE_SLOW;
    const int tileFast0 = ET_TILE_FAST0;
    // first grown tile column and first masked row in the image
    const int slow0 = tileSlow0 - DT_HALO_SLOW;
    const int maskedFast0 = tileFast0 - PAD;
    fillDetectTile(input, tile, slow0 - PAD, tileFast0 - DT_HALO_FAST - PAD, width, height);
    loadCoefficients(coeffs, coef);
    barrier(CLK_LOCAL_MEM_FENCE);

    // a failed solve skips the work, the barriers stay outside of the branches
    const int stopped = *stopFlag;
    // e of the own tile patches and |e| * w of the halo patches wait in registers until no work-item reads the image tile
    float eu[DT_OWN][ET_OUTPUTS];
    float masked[DT_ROUNDS][ET_OUTPUTS];
    #pragma unroll
    for (int own = 0; own < DT_OWN; own++)
        #pragma unroll
        for (int o = 0; o < ET_OUTPUTS; o++)
            eu[own][o] = 0.0f;
    #pragma unroll
    for (int round = 0; round < DT_ROUNDS; round++) {
        const int patch = lid + (round * WG_SIZE);
        if (!stopped && patch < DT_PATCHES) {
            const int2 position = detectPatchPosition(patch);
            if (round < DT_OWN) {
                predictionErrorTile(tile, DT_IMAGE_FAST, coef, position.x * ET_COLS, position.y * ET_ROWS, eu[round]);
            } else {
                float e[ET_OUTPUTS];
                predictionErrorTile(tile, DT_IMAGE_FAST, coef, position.x * ET_COLS, position.y * ET_ROWS, e);
                maskPatch(w, e, slow0 + (position.x * ET_COLS), tileFast0 - DT_HALO_FAST + (position.y * ET_ROWS), width, height, masked[round]);
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    #pragma unroll
    for (int round = 0; round < DT_ROUNDS; round++) {
        const int patch = lid + (round * WG_SIZE);
        if (!stopped && patch < DT_PATCHES) {
            const int2 position = detectPatchPosition(patch);
            // own patches load w after the barrier, their |e| * w would need 8 more registers each
            if (round < DT_OWN)
                maskPatch(w, eu[round], slow0 + (position.x * ET_COLS), tileFast0 - DT_HALO_FAST + (position.y * ET_ROWS), width, height, masked[round]);
            const int row0 = (position.y * ET_ROWS) - DT_HALO_FAST + PAD;
            #pragma unroll
            for (int c = 0; c < ET_COLS; c++) {
                #pragma unroll
                for (int r = 0; r < ET_ROWS; r++)
                    if (row0 + r >= 0 && row0 + r < DT_MASKED_FAST)
                        tile[(((position.x * ET_COLS) + c) * DT_MASKED_FAST) + row0 + r] = masked[round][(c * ET_ROWS) + r];
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // outside the image |e| * w repeats the nearest image pixel (the clamped reads of a full-size mask), outputs read at most PAD
    // pixels out: the rows above and below the image part of the tile first, then the columns left and right of it
    const int insideSlow0 = max(-slow0, 0), insideSlow1 = min(width - slow0, DT_MASKED_SLOW);
    const int insideFast0 = max(-maskedFast0, 0), insideFast1 = min(height - maskedFast0, DT_MASKED_FAST);
    const int ringSlow0 = max(insideSlow0 - PAD, 0), ringSlow1 = min(insideSlow1 + PAD, DT_MASKED_SLOW);
    const int ringFast0 = max(insideFast0 - PAD, 0), ringFast1 = min(insideFast1 + PAD, DT_MASKED_FAST);
    const int rowsAbove = insideFast0 - ringFast0, outsideRows = rowsAbove + (ringFast1 - insideFast1);
    const int colsLeft = insideSlow0 - ringSlow0, outsideCols = colsLeft + (ringSlow1 - insideSlow1);
    const int rowElements = outsideRows * (ringSlow1 - ringSlow0);
    const int outsideElements = stopped ? 0 : rowElements + (outsideCols * (insideFast1 - insideFast0));
    for (int i = lid; i < outsideElements; i += WG_SIZE) {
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
        tile[(c * DT_MASKED_FAST) + r] = tile[(clamp(c, insideSlow0, insideSlow1 - 1) * DT_MASKED_FAST) + clamp(r, insideFast0, insideFast1 - 1)];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // out-of-bounds pixels or failed solves contribute zero
    float threadDot = 0.0f;
    float threadNormU = 0.0f;
    float threadNormZ = 0.0f;
    if (!stopped) {
        #pragma unroll
        for (int own = 0; own < DT_OWN; own++) {
            float ez[ET_OUTPUTS];
            predictionErrorTile(tile, DT_MASKED_FAST, coef, DT_HALO_SLOW - PAD + ET_SLOW0 + (own * ET_TILE_SLOW), ET_FAST0, ez);
            const int x0 = tileSlow0 + ET_SLOW0 + (own * ET_TILE_SLOW);
            const int y0 = tileFast0 + ET_FAST0;
            #pragma unroll
            for (int c = 0; c < ET_COLS; c++) {
                if (x0 + c >= width)
                    continue;
                #pragma unroll
                for (int r = 0; r < ET_ROWS; r++) {
                    const int inside = y0 + r < height;
                    const float e = inside ? eu[own][(c * ET_ROWS) + r] : 0.0f;
                    const float z = inside ? ez[(c * ET_ROWS) + r] : 0.0f;
                    threadDot += e * z;
                    threadNormU += e * e;
                    threadNormZ += z * z;
                }
            }
        }
    }

    // the reduction scratch reuses the tile, every work-item must be done reading it
    barrier(CLK_LOCAL_MEM_FENCE);
    __local float* dotCache = tile;
    __local float* normUCache = tile + WG_SIZE;
    __local float* normZCache = tile + (2 * WG_SIZE);
    REDUCE_SUM_3(lid, WG_SIZE / 2, dotCache, normUCache, normZCache, threadDot, threadNormU, threadNormZ);
    if (lid == 0) {
        const int groupId = (get_group_id(1) * get_num_groups(0)) + get_group_id(0);
        partialDots[groupId] = dotCache[0];
        partialNormU[groupId] = normUCache[0];
        partialNormZ[groupId] = normZCache[0];
    }
}

// in-order queue boundary publishes partial sums, atomics limited to workgroup scope
__kernel __attribute__((reqd_work_group_size(WG_SIZE, 1, 1))) void finalize_correlation(__global const float* restrict dots,
    __global const float* restrict normsU, __global const float* restrict normsZ, __global float* restrict correlation,
    const int numGroups, __local float* restrict reductionScratch)
{
    const int lid = get_local_id(0);
    __local float* dotCache = reductionScratch;
    __local float* normUCache = reductionScratch + WG_SIZE;
    __local float* normZCache = reductionScratch + (2 * WG_SIZE);
    float totalDot = 0.0f;
    float totalNormU = 0.0f;
    float totalNormZ = 0.0f;
    for (int i = lid; i < numGroups; i += WG_SIZE) {
        totalDot += dots[i];
        totalNormU += normsU[i];
        totalNormZ += normsZ[i];
    }
    REDUCE_SUM_3(lid, WG_SIZE / 2, dotCache, normUCache, normZCache, totalDot, totalNormU, totalNormZ);
    if (lid == 0) {
        const float normU = sqrt(normUCache[0]);
        const float normZ = sqrt(normZCache[0]);
        *correlation = (normU > 1e-12f && normZ > 1e-12f) ? (dotCache[0] / (normU * normZ)) : 0.0f;
    }
}

)CLC"
                                   R"CLC(

// computes embedding strength and checks whether the image is flat: sumSq[0] = sum(u^2) (fixed point), sumSq[1] = max|e| (float bits)
WM_INLINE float embedStrength(__global const ulong* restrict sumSq, const float strengthNumerator) {
    const float uSumSquared = toUnscaledFloat(sumSq[0]);
    const float normFactor = 1.0f / ((as_float((uint)sumSq[1]) + 1.0e-6f) * ME_MASK_PRESCALE);
    const float normalizedSumSquared = uSumSquared * (normFactor * normFactor);
    return (normalizedSumSquared > 1e-3f) ? (strengthNumerator * rsqrt(uSumSquared)) : 0.0f;
}

// slot 2 marks a skipped image and slot 3 counts skipped frames
WM_INLINE void recordStrength(__global ulong* restrict sumSq, const float strength) {
    if (get_global_id(0) == 0 && get_global_id(1) == 0) {
        sumSq[2] = strength == 0.0f;
        sumSq[3] += strength == 0.0f;
    }
}

// rounds and clamps float values to 8-bit pixels
WM_INLINE uchar toPixel(const float value) { return convert_uchar(clamp(value + 0.5f, 0.0f, 255.0f)); }
WM_INLINE uchar4 toPixels4(const float4 values) { return convert_uchar4(clamp(values + 0.5f, 0.0f, 255.0f)); }

// adds watermark to RGB channels: output = input + strength * u
__kernel void apply_watermark_rgb(__global const uchar* restrict input, __global const half* restrict u, __global ulong* restrict sumSq, __global uchar* restrict output,
    const float strengthNumerator, const int planeElements)
{
    const float strength = embedStrength(sumSq, strengthNumerator);
    recordStrength(sumSq, strength);
    const int stride = get_global_size(0);
    // vload4 / vstore4 need only element alignment: the planes do not have to start at a multiple of 4 pixels
    const int planeVectors = planeElements / 4;
    for (int v = get_global_id(0); v < planeVectors; v += stride) {
        const float4 us = vload_half4(v, u) * strength;
        for (int c = 0; c < 3; c++)
            vstore4(toPixels4(convert_float4(vload4(v, input + c * planeElements)) + us), v, output + c * planeElements);
    }
    for (int i = planeVectors * 4 + get_global_id(0); i < planeElements; i += stride) {
        const float us = vload_half(i, u) * strength;
        for (int c = 0; c < 3; c++)
            output[i + c * planeElements] = toPixel(convert_float(input[i + c * planeElements]) + us);
    }
}

// adds watermark to grayscale image: output = luma + strength * u
__kernel void apply_watermark_gray(__global const float* restrict input, __global const half* restrict u, __global ulong* restrict sumSq, __global uchar* restrict output,
    const float strengthNumerator, const int planeElements)
{
    const float strength = embedStrength(sumSq, strengthNumerator);
    recordStrength(sumSq, strength);
    const int stride = get_global_size(0);
    const int planeVectors = planeElements / 4;
    for (int v = get_global_id(0); v < planeVectors; v += stride)
        vstore4(toPixels4(vload4(v, input) + vload_half4(v, u) * strength), v, output);
    for (int i = planeVectors * 4 + get_global_id(0); i < planeElements; i += stride)
        output[i] = toPixel(input[i] + vload_half(i, u) * strength);
}

// grayscale embedding transposing column-major input to row-major output via local memory
#define TR_TILE 32
#define TR_ROWS (WG_SIZE / TR_TILE)
__kernel __attribute__((reqd_work_group_size(TR_TILE, TR_ROWS, 1))) void apply_watermark_row_major(__global const float* restrict input, __global const half* restrict u,
    __global ulong* restrict sumSq, __global uchar* restrict output, const float strengthNumerator, const int width, const int height)
{
    __local uchar tile[TR_TILE][TR_TILE + 4];
    const float strength = embedStrength(sumSq, strengthNumerator);
    recordStrength(sumSq, strength);
    const int row = get_group_id(0) * TR_TILE + get_local_id(0);
    for (int i = get_local_id(1); i < TR_TILE; i += TR_ROWS) {
        const int col = get_group_id(1) * TR_TILE + i;
        if (row < height && col < width) {
            const int idx = col * height + row;
            tile[i][get_local_id(0)] = toPixel(input[idx] + vload_half(idx, u) * strength);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int outCol = get_group_id(1) * TR_TILE + get_local_id(0);
    for (int i = get_local_id(1); i < TR_TILE; i += TR_ROWS) {
        const int outRow = get_group_id(0) * TR_TILE + i;
        if (outRow < height && outCol < width)
            output[outRow * width + outCol] = tile[get_local_id(0)][i];
    }
}

)CLC"
                                   R"CLC(

// autocorrelation shift layout for fast prediction system assembly
// sums unique spatial shifts over the inner area, then adds border lines and corners
#define MAX_SHIFT             (WINDOW_SIZE - 1)
#define SHIFT_SPAN            ((2 * MAX_SHIFT) + 1)
// keep only unique shift directions (dc > 0 or dc == 0 with dr >= 0)
#define NUM_SHIFTS            (((SHIFT_SPAN * SHIFT_SPAN) + 1) / 2)
// the slot after the shifts holds the sum of the centered pixels
#define FIRST_ORDER_SLOT      NUM_SHIFTS
#define NUM_SLOTS             (NUM_SHIFTS + 1)
// border rows and columns outside the inner image area
#define BORDER_SIZE           (4 * PAD)
// layout of fixed point sums for inner area, border rows, and border columns
#define BORDER_ROWS_OFFSET     NUM_SLOTS
#define BORDER_COLS_OFFSET     (NUM_SLOTS + (NUM_SLOTS * BORDER_SIZE))
#define SHIFT_SUMS_SIZE    (NUM_SLOTS * (1 + (2 * BORDER_SIZE)))
// only the sums need clearing because each image overwrites the center
#define CENTER_SLOT        SHIFT_SUMS_SIZE
// scaling by a power of two avoids extra rounding
#define FIXED_SCALE       16384.0f
#define SHIFT_INDEX(dr, dc)   ((dc) == 0 ? (dr) : (MAX_SHIFT + 1) + (((dc) - 1) * SHIFT_SPAN) + ((dr) + MAX_SHIFT))
// first shift index for column offset dc
#define FIRST_SHIFT(dc)       ((dc) == 0 ? 0 : SHIFT_INDEX(-MAX_SHIFT, dc))
#define SHIFT_END(dc)         ((dc) > MAX_SHIFT ? NUM_SLOTS : FIRST_SHIFT(dc))
// number of column shift groups to keep register usage in check
#define SHIFT_GROUPS     (WINDOW_SIZE >= 9 ? 3 : (WINDOW_SIZE >= 7 ? 2 : 1))
// number of neighboring inner columns processed per task
#define INTERIOR_COLS       (WINDOW_SIZE >= 7 ? 2 : 1)
// number of rows processed per task
#define INTERIOR_RUN        8
#define HALO                8
#define GROUP_FIRST_DC(g)   (((g) * (MAX_SHIFT + 1)) / SHIFT_GROUPS)
#define GROUP_SHIFTS(g)       (SHIFT_END(GROUP_FIRST_DC((g) + 1)) - FIRST_SHIFT(GROUP_FIRST_DC(g)))
// maximum number of shifts assigned to any single group
#define MAX_OF(a, b)      ((a) > (b) ? (a) : (b))
#define GROUP_SHIFTS_OR0(g)   ((g) < SHIFT_GROUPS ? GROUP_SHIFTS(g) : 0)
#define MAX_GROUP_SHIFTS      MAX_OF(MAX_OF(MAX_OF(GROUP_SHIFTS_OR0(0), GROUP_SHIFTS_OR0(1)), MAX_OF(GROUP_SHIFTS_OR0(2), GROUP_SHIFTS_OR0(3))), \
                                MAX_OF(MAX_OF(GROUP_SHIFTS_OR0(4), GROUP_SHIFTS_OR0(5)), MAX_OF(GROUP_SHIFTS_OR0(6), MAX_OF(GROUP_SHIFTS_OR0(7), GROUP_SHIFTS_OR0(8)))))
// copy border rows to row-major format for p >= 7 to speed up memory access
#define COPY_BORDER_ROWS      (WINDOW_SIZE >= 7)
#define BORDER_COPY_ROWS          (6 * PAD)
// number of shifts reduced per pass
#define RED_CHUNK           16
#define RED_SLICES          (WG_SIZE / RED_CHUNK)

// maps a border index to the unclamped row or column coordinate
WM_INLINE int borderToCoord(const int border, const int size) { return border < 2 * PAD ? border - PAD : size - (3 * PAD) + border; }
WM_INLINE int borderCopyRow(const int row, const int height) { return row < BORDER_COPY_ROWS / 2 ? row : row - height + BORDER_COPY_ROWS; }

// reads an image pixel with edge clamping
WM_INLINE float clampedPixel(const __global float* restrict input, const int r, const int c, const int width, const int height) {
    return input[((size_t)clamp(c, 0, width - 1) * height) + clamp(r, 0, height - 1)];
}

// cuda port of the center pixel computation
WM_INLINE float centerValue(const __global float* restrict input, const int width, const int height) {
    int sum = 0;
    #pragma unroll
    for (int i = 1; i < 8; i += 2) {
        #pragma unroll
        for (int j = 1; j < 8; j += 2)
            sum += (int)(input[((size_t)((j * width) / 8) * height) + ((i * height) / 8)] + 0.5f);
    }
    return (float)((sum + 8) / 16);
}

// unsigned atomic adds work for negative sums in two's complement
WM_INLINE ulong toFixed(const float value) { return as_ulong(convert_long_rte(value * FIXED_SCALE)); }

// reduces work-item sums through subgroups or local memory, then atomically adds fixed-point totals
WM_INLINE void reduceShiftSums(const float* restrict sums, const int num, __global ulong* restrict output, const int stride, __local float* restrict scratch) {
    const int lid = get_local_id(0);
#if defined(WM_USE_SUBGROUPS)
    const uint subgroupCount = get_num_sub_groups();
    // subgroups publish one sum per shift, workgroup combines subgroup totals
    #pragma unroll
    for (int i = 0; i < MAX_GROUP_SHIFTS; i++) {
        const float value = sub_group_reduce_add(i < num ? sums[i] : 0.0f);
        if (get_sub_group_local_id() == 0)
            scratch[(i * subgroupCount) + get_sub_group_id()] = value;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = lid; i < num; i += WG_SIZE) {
        float total = 0.0f;
        for (uint s = 0; s < subgroupCount; s++)
            total += scratch[(i * subgroupCount) + s];
        atom_add(output + (i * stride), toFixed(total));
    }
#else
    __local float* partial = scratch + (RED_CHUNK * WG_SIZE);
    #pragma unroll
    for (int base = 0; base < MAX_GROUP_SHIFTS; base += RED_CHUNK) {
        if (base < num) {
            #pragma unroll
            for (int i = 0; i < RED_CHUNK; i++)
                scratch[(i * WG_SIZE) + lid] = base + i < num ? sums[base + i] : 0.0f;
            barrier(CLK_LOCAL_MEM_FENCE);
            const int shift = lid / RED_SLICES;
            const int slice = lid % RED_SLICES;
            float value = 0.0f;
            #pragma unroll
            for (int s = 0; s < WG_SIZE / RED_SLICES; s++)
                value += scratch[(shift * WG_SIZE) + (s * RED_SLICES) + slice];
            partial[(shift * RED_SLICES) + slice] = value;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lid < RED_CHUNK && base + lid < num) {
                float total = 0.0f;
                for (int s = 0; s < RED_SLICES; s++)
                    total += partial[(lid * RED_SLICES) + s];
                atom_add(output + ((base + lid) * stride), toFixed(total));
            }
        }
    }
#endif
}

// accumulates shift sums for INTERIOR_RUN rows across neighboring columns
WM_INLINE void sumColumnRun(const __global float* restrict input, const int c, const int r0, const int width, const int height, float* restrict sums, const int dc0, const int dc1,
    const int cols, const int validCols, const float center)
{
    // vload4 needs only element alignment: the vector loads work for any column height
    const bool interiorRun = r0 >= PAD && r0 + INTERIOR_RUN <= height - PAD;
    // skip border rows here because they are counted separately
    float a[2 * INTERIOR_RUN];
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        if (j >= cols)
            continue;
        const __global float* colA = input + ((size_t)clamp(c + j, 0, width - 1) * height);
        const float mask = j < validCols ? 1.0f : 0.0f;
        if (interiorRun) {
            #pragma unroll
            for (int v = 0; v < INTERIOR_RUN; v += 4) {
                const float4 f = (vload4(0, colA + r0 + v) - center) * mask;
                a[(j * INTERIOR_RUN) + v + 0] = f.x;
                a[(j * INTERIOR_RUN) + v + 1] = f.y;
                a[(j * INTERIOR_RUN) + v + 2] = f.z;
                a[(j * INTERIOR_RUN) + v + 3] = f.w;
            }
        } else {
            #pragma unroll
            for (int t = 0; t < INTERIOR_RUN; t++) {
                const int r = r0 + t;
                a[(j * INTERIOR_RUN) + t] = (r >= PAD && r < height - PAD) ? (colA[r] - center) * mask : 0.0f;
            }
        }
    }
    // reuse -center * columnSum (cuda port)
    float start[2];
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        if (j >= cols)
            continue;
        float columnSum = 0.0f;
        #pragma unroll
        for (int t = 0; t < INTERIOR_RUN; t++)
            columnSum += a[(j * INTERIOR_RUN) + t];
        start[j] = -center * columnSum;
        if (dc1 > MAX_SHIFT)
            sums[FIRST_ORDER_SLOT - FIRST_SHIFT(dc0)] += columnSum;
    }

    const bool fastWindow = r0 - HALO >= 0 && r0 + INTERIOR_RUN + HALO <= height;
    #pragma unroll
    for (int k = dc0; k < dc1 + cols - 1; k++) {
        const __global float* colB = input + ((size_t)clamp(c + k, 0, width - 1) * height);
        float w[INTERIOR_RUN + (2 * HALO)];
        if (fastWindow) {
            #pragma unroll
            for (int v = 0; v < INTERIOR_RUN + (2 * HALO); v += 4) {
                const float4 f = vload4(0, colB + r0 - HALO + v);
                w[v + 0] = f.x;
                w[v + 1] = f.y;
                w[v + 2] = f.z;
                w[v + 3] = f.w;
            }
        } else {
            #pragma unroll
            for (int v = 0; v < INTERIOR_RUN + (2 * HALO); v++)
                w[v] = colB[clamp(r0 - HALO + v, 0, height - 1)];
        }
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            const int dc = k - j;
            if (j >= cols || dc < dc0 || dc >= dc1)
                continue;
            #pragma unroll
            for (int dr = -MAX_SHIFT; dr <= MAX_SHIFT; dr++) {
                if (dc == 0 && dr < 0)
                    continue; // skip opposite shift already covered
                float sum = start[j];
                #pragma unroll
                for (int t = 0; t < INTERIOR_RUN; t++)
                    sum = fma(a[(j * INTERIOR_RUN) + t], w[t + HALO + dr], sum);
                sums[SHIFT_INDEX(dr, dc) - FIRST_SHIFT(dc0)] += sum;
            }
        }
    }
}

)CLC"
                                   R"CLC(

// returns pointer to image row in either row-major copy or column-major source
WM_INLINE const __global float* borderRowPointer(const __global float* restrict source, const int imageRow, const int width, const int height) {
    const int clamped = clamp(imageRow, 0, height - 1);
#if COPY_BORDER_ROWS
    return source + ((size_t)borderCopyRow(clamped, height) * width);
#else
    return source + clamped;
#endif
}

// accumulates shift sums along a border row for columns in range
WM_INLINE void sumRowRun(const __global float* restrict source, const int r, const int c0, const int width, const int height, float* restrict sums, const int dc0, const int dc1,
    const float center) {
    const size_t columnStride = COPY_BORDER_ROWS ? 1 : height;
    const __global float* rowA = borderRowPointer(source, r, width, height);
    float a[INTERIOR_RUN];
    #pragma unroll
    for (int t = 0; t < INTERIOR_RUN; t++) {
        const int c = c0 + t;
        a[t] = (c >= PAD && c < width - PAD) ? rowA[c * columnStride] - center : 0.0f;
    }
    float runSum = 0.0f;
    #pragma unroll
    for (int t = 0; t < INTERIOR_RUN; t++)
        runSum += a[t];
    const float start = -center * runSum;
    if (dc1 > MAX_SHIFT)
        sums[FIRST_ORDER_SLOT - FIRST_SHIFT(dc0)] += runSum;
    #pragma unroll
    for (int dr = -MAX_SHIFT; dr <= MAX_SHIFT; dr++) {
        const __global float* rowB = borderRowPointer(source, r + dr, width, height);
        float w[INTERIOR_RUN + MAX_SHIFT];
        #pragma unroll
        for (int v = 0; v < INTERIOR_RUN + (dc1 - 1 - dc0); v++)
            w[v] = rowB[clamp(c0 + dc0 + v, 0, width - 1) * columnStride];
        #pragma unroll
        for (int dc = dc0; dc < dc1; dc++) {
            if (dc == 0 && dr < 0)
                continue; // skip opposite shift already covered
            float sum = start;
            #pragma unroll
            for (int t = 0; t < INTERIOR_RUN; t++)
                sum = fma(a[t], w[t + dc - dc0], sum);
            sums[SHIFT_INDEX(dr, dc) - FIRST_SHIFT(dc0)] += sum;
        }
    }
}

// copies top and bottom border rows into a contiguous row-major buffer: slots [0, 3 * PAD) hold the top image rows and slots
// [3 * PAD, 6 * PAD) the bottom ones (borderCopyRow maps an image row to its slot). For small images (height < 6 * PAD) the two parts
// clamp source row inside image bounds
__kernel void me_copy_border_rows(__global const float* restrict input, __global float* restrict borderCopy, const int width, const int height) {
    const int total = BORDER_COPY_ROWS * width;
    for (int i = get_global_id(0); i < total; i += get_global_size(0)) {
        const int row = i % BORDER_COPY_ROWS;
        const int col = i / BORDER_COPY_ROWS;
        const int imageRow = clamp(row < BORDER_COPY_ROWS / 2 ? row : height - BORDER_COPY_ROWS + row, 0, height - 1);
        borderCopy[((size_t)row * width) + col] = input[((size_t)col * height) + imageRow];
    }
}

// dispatches inner tasks or border lines for one column shift group
WM_INLINE void shiftSumsGroup(__global const float* restrict input, __global const float* restrict borderRowsCopy, __global ulong* restrict shiftSums, const int width, const int height,
    const bool isBorder, const int groupBlock, const int interiorBlocks, const int borderBlocksPerLine, __local float* restrict scratch, const int dc0, const int dc1)
{
    const int shift0 = FIRST_SHIFT(dc0);
    const int num = SHIFT_END(dc1) - shift0;
    const int lid = get_local_id(0);
    const float center = centerValue(input, width, height);
    if (get_group_id(0) == 0 && lid == 0)
        shiftSums[CENTER_SLOT] = (ulong)center;
    float sums[MAX_GROUP_SHIFTS];
    #pragma unroll
    for (int i = 0; i < MAX_GROUP_SHIFTS; i++)
        sums[i] = 0.0f;
    if (!isBorder) {
        const int runsPerColumn = (height + INTERIOR_RUN - 1) / INTERIOR_RUN;
        const int interiorColumns = width - (2 * PAD);
        const int totalTasks = runsPerColumn * ((interiorColumns + INTERIOR_COLS - 1) / INTERIOR_COLS);
        const int stride = (interiorBlocks / SHIFT_GROUPS) * WG_SIZE;
        for (int task = (groupBlock * WG_SIZE) + lid; task < totalTasks; task += stride) {
            const int c = INTERIOR_COLS * (task / runsPerColumn);
            sumColumnRun(input, PAD + c, (task % runsPerColumn) * INTERIOR_RUN, width, height, sums, dc0, dc1, INTERIOR_COLS, min(INTERIOR_COLS, interiorColumns - c), center);
        }
        reduceShiftSums(sums, num, shiftSums + shift0, 1, scratch);
    } else {
        const int line = groupBlock / borderBlocksPerLine;
        const int lineBlock = groupBlock % borderBlocksPerLine;
        const bool isBorderRow = line < BORDER_SIZE;
        const int border = isBorderRow ? line : line - BORDER_SIZE;
        const int fixedCoord = borderToCoord(border, isBorderRow ? height : width);
        const int runs = ((isBorderRow ? width : height) + INTERIOR_RUN - 1) / INTERIOR_RUN;
        for (int run = (lineBlock * WG_SIZE) + lid; run < runs; run += borderBlocksPerLine * WG_SIZE) {
            if (isBorderRow)
                sumRowRun(COPY_BORDER_ROWS ? borderRowsCopy : input, fixedCoord, run * INTERIOR_RUN, width, height, sums, dc0, dc1, center);
            else
                sumColumnRun(input, fixedCoord, run * INTERIOR_RUN, width, height, sums, dc0, dc1, 1, 1, center);
        }
        __global ulong* output = shiftSums + (isBorderRow ? BORDER_ROWS_OFFSET : BORDER_COLS_OFFSET) + (shift0 * BORDER_SIZE) + border;
        reduceShiftSums(sums, num, output, BORDER_SIZE, scratch);
    }
}

// single-launch kernel computing all inner and border shift sums
__kernel __attribute__((reqd_work_group_size(WG_SIZE, 1, 1))) void me_shift_sums(__global const float* restrict input, __global const float* restrict borderRowsCopy,
    __global ulong* restrict shiftSums, const int width, const int height, const int interiorBlocks, const int borderBlocksPerLine, __local float* restrict scratch)
{
    const int blockId = get_group_id(0);
    const bool isBorder = blockId >= interiorBlocks;
    const int localBlock = isBorder ? blockId - interiorBlocks : blockId;
    const int group = localBlock % SHIFT_GROUPS;
    const int groupBlock = localBlock / SHIFT_GROUPS;
    // branch per column shift group so ranges are compile time constants
#define SHIFT_GROUP(G)                                                                                                                             \
    if (group == (G)) {                                                                                                                          \
        shiftSumsGroup(input, borderRowsCopy, shiftSums, width, height, isBorder, groupBlock, interiorBlocks, borderBlocksPerLine, scratch, GROUP_FIRST_DC(G), \
            GROUP_FIRST_DC((G) + 1));                                                                                                            \
        return;                                                                                                                                  \
    }
    SHIFT_GROUP(0)
#if SHIFT_GROUPS > 1
    SHIFT_GROUP(1)
#endif
#if SHIFT_GROUPS > 2
    SHIFT_GROUP(2)
#endif
#if SHIFT_GROUPS > 3
    SHIFT_GROUP(3)
#endif
#if SHIFT_GROUPS > 4
    SHIFT_GROUP(4)
#endif
#if SHIFT_GROUPS > 5
    SHIFT_GROUP(5)
#endif
#if SHIFT_GROUPS > 6
    SHIFT_GROUP(6)
#endif
#if SHIFT_GROUPS > 7
    SHIFT_GROUP(7)
#endif
#if SHIFT_GROUPS > 8
    SHIFT_GROUP(8)
#endif
#undef SHIFT_GROUP
}

)CLC"
                                   R"CLC(

// converts a packed lower triangular index to row and column coordinates
WM_INLINE int2 packedToRowCol(const int k) {
    int r = (int)(0.5f * (sqrt(1.0f + 8.0f * k) - 1.0f));
    if ((r * (r + 1)) / 2 > k)
        r--;
    if (((r + 1) * (r + 2)) / 2 <= k)
        r++;
    return (int2)(r, k - (r * (r + 1)) / 2);
}

// converts solver variable index to row-major coefficient index
WM_INLINE int coefficientIndex(const int k) {
    const int kPixel = k + (k >= WINDOW_CENTER);
    const int r = kPixel / WINDOW_SIZE;
    const int originalPixel = (kPixel * WINDOW_SIZE) - (r * NEIGHB_SIZE);
    return originalPixel - (originalPixel > WINDOW_CENTER);
}

// rowLo and colLo include the border padding
WM_INLINE ulong firstOrderSum(__global const float* restrict input, __global const ulong* restrict shiftSums, const int rowLo, const int colLo, const int width, const int height,
    const float center) {
    ulong fixedSum = shiftSums[FIRST_ORDER_SLOT];
    #pragma unroll
    for (int i = 0; i < 2 * PAD; i++)
        fixedSum += shiftSums[BORDER_ROWS_OFFSET + (FIRST_ORDER_SLOT * BORDER_SIZE) + rowLo + i] + shiftSums[BORDER_COLS_OFFSET + (FIRST_ORDER_SLOT * BORDER_SIZE) + colLo + i];
    float corners = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2 * PAD; i++) {
        const int r = borderToCoord(rowLo + i, height);
        #pragma unroll
        for (int j = 0; j < 2 * PAD; j++)
            corners += clampedPixel(input, r, borderToCoord(colLo + j, width), width, height) - center;
    }
    return fixedSum + toFixed(corners);
}

// builds one entry of the solver system from inner shift sums, borders, and corners
WM_INLINE ulong buildSystemEntry(__global const float* restrict input, __global const ulong* restrict shiftSums, const int entry, const int width, const int height, const float center) {
    const int rxOffset = (NEIGHB_SIZE * (NEIGHB_SIZE + 1)) / 2;
    int wa, wb;
    if (entry < rxOffset) {
        const int2 coords = packedToRowCol(entry);
        const int ea = coefficientIndex(coords.x);
        const int eb = coefficientIndex(coords.y);
        wa = ea + (ea >= WINDOW_CENTER);
        wb = eb + (eb >= WINDOW_CENTER);
    } else {
        const int ea = coefficientIndex(entry - rxOffset);
        wa = ea + (ea >= WINDOW_CENTER);
        wb = WINDOW_CENTER;
    }
    // map window coordinates to shift offset, swapping direction if needed
    int baseRow = (wa % WINDOW_SIZE) - PAD, baseCol = (wa / WINDOW_SIZE) - PAD;
    int dr = (wb % WINDOW_SIZE) - (wa % WINDOW_SIZE), dc = (wb / WINDOW_SIZE) - (wa / WINDOW_SIZE);
    if (dc < 0 || (dc == 0 && dr < 0)) {
        baseRow += dr;
        baseCol += dc;
        dr = -dr;
        dc = -dc;
    }
    const int shift = SHIFT_INDEX(dr, dc);
    // accumulate border sums across the contiguous window range
    const int rowLo = baseRow + PAD;
    const int colLo = baseCol + PAD;
    ulong fixedSum = shiftSums[shift];
    #pragma unroll
    for (int i = 0; i < 2 * PAD; i++)
        fixedSum += shiftSums[BORDER_ROWS_OFFSET + (shift * BORDER_SIZE) + rowLo + i] + shiftSums[BORDER_COLS_OFFSET + (shift * BORDER_SIZE) + colLo + i];
    float corners = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2 * PAD; i++) {
        const int r = borderToCoord(rowLo + i, height);
        #pragma unroll
        for (int j = 0; j < 2 * PAD; j++) {
            const int c = borderToCoord(colLo + j, width);
            corners += (clampedPixel(input, r, c, width, height) - center) * (clampedPixel(input, r + dr, c + dc, width, height) - center);
        }
    }
    // undo centering here because the solver needs products of the original pixels
    const ulong m = (ulong)center;
    const ulong first = firstOrderSum(input, shiftSums, rowLo, colLo, width, height, center) + firstOrderSum(input, shiftSums, rowLo + dr, colLo + dc, width, height, center);
    return fixedSum + toFixed(corners) + (m * first) + ((ulong)width * (ulong)height * m * m * (ulong)FIXED_SCALE);
}

// assembles the solver matrix entries in parallel across work-items
__kernel void me_build_system(__global const float* restrict input, __global const ulong* restrict shiftSums, __global ulong* restrict system, const int width, const int height) {
    const int entry = get_global_id(0);
    if (entry < ((NEIGHB_SIZE * (NEIGHB_SIZE + 1)) / 2) + NEIGHB_SIZE)
        system[entry] = buildSystemEntry(input, shiftSums, entry, width, height, (float)shiftSums[CENTER_SLOT]);
}

)CLC"
                                   R"CLC(

// emulated double precision using float2 (x = hi, y = lo) for roughly 48 bits of precision
#pragma OPENCL FP_CONTRACT OFF

// exact sum of two floats using Dekker addition
WM_INLINE float2 ffTwoSum(const float a, const float b) {
    const float s = a + b;
    const float v = s - a;
    return (float2)(s, (a - (s - v)) + (b - v));
}
// fast exact sum when magnitude of a is greater than or equal to b
WM_INLINE float2 ffQuickTwoSum(const float a, const float b) {
    const float s = a + b;
    return (float2)(s, b - (s - a));
}
// exact product of two floats using FMA
WM_INLINE float2 ffTwoProd(const float a, const float b) {
    const float p = a * b;
    return (float2)(p, fma(a, b, -p));
}
// exact conversion from ulong to float-float
WM_INLINE float2 ffFromUlong(const ulong value) {
    const float h = convert_float_rte(value);
    return ffQuickTwoSum(h, (float)((long)value - convert_long(h)));
}
WM_INLINE float ffToFloat(const float2 a) { return a.x + a.y; }
WM_INLINE float2 ffMul(const float2 a, const float2 b) {
    float2 p = ffTwoProd(a.x, b.x);
    p.y = fma(a.x, b.y, fma(a.y, b.x, p.y));
    return ffQuickTwoSum(p.x, p.y);
}
// computes c - a * b with fast error compensation for Cholesky updates
WM_INLINE float2 ffFnma(const float2 a, const float2 b, const float2 c) {
    const float ph = a.x * b.x;
    const float pl = fma(a.x, b.y, fma(a.y, b.x, fma(a.x, b.x, -ph)));
    const float2 s = ffTwoSum(c.x, -ph);
    return ffQuickTwoSum(s.x, s.y + (c.y - pl));
}
// fast reciprocal square root refined with one float-float Newton step
WM_INLINE float2 ffRsqrt(const float2 v) {
    const float h = rsqrt(v.x);
    const float2 vh2 = ffMul(v, ffTwoProd(h, h));
    const float r = (1.0f - vh2.x) - vh2.y;
    return ffQuickTwoSum(h, 0.5f * h * r);
}

// blocked Cholesky solver in float-float arithmetic using panel updates
// panels factor 8 columns at a time, followed by a trailing submatrix update
#define NB                  8
#define PACKED_SIZE         ((NEIGHB_SIZE * (NEIGHB_SIZE + 1)) / 2)
#define SYSTEM_SIZE         (PACKED_SIZE + NEIGHB_SIZE)
// dense panel buffer for trailing submatrix update
#define PANEL_STRIDE        ((2 * NB) + 4)
#define PANEL_SIZE          ((NEIGHB_SIZE - NB) * PANEL_STRIDE)
#define ROWS_PER_ITEM       ((NEIGHB_SIZE + WG_SIZE - 1) / WG_SIZE)

WM_INLINE int packedIndex(const int r, const int c) { return ((r * (r + 1)) / 2) + c; }

// updates trailing submatrix A22 using outer product of panel L21
WM_INLINE void choleskyTrailingUpdate(__local float2* restrict sA, __local const float* restrict sPanel, const int k0) {
    const int first = k0 + NB;
    const int rows = NEIGHB_SIZE - first;
    const int trailing = (rows * (rows + 1)) / 2;
    for (int e = get_local_id(0); e < trailing; e += WG_SIZE) {
        const int2 coords = packedToRowCol(e);
        __local const float4* rowI = (__local const float4*)(sPanel + (coords.x * PANEL_STRIDE));
        __local const float4* rowJ = (__local const float4*)(sPanel + (coords.y * PANEL_STRIDE));
        float pi[2 * NB], pj[2 * NB];
        #pragma unroll
        for (int v = 0; v < (2 * NB) / 4; v++) {
            vstore4(rowI[v], v, pi);
            vstore4(rowJ[v], v, pj);
        }
        const int index = packedIndex(first + coords.x, first + coords.y);
        // accumulate low parts first and normalize once at the end
        const float2 acc = sA[index];
        float hi = acc.x, lo = acc.y;
        #pragma unroll
        for (int m = 0; m < NB; m++) {
            const float ph = pi[m] * pj[m];
            const float pl = fma(pi[m], pj[NB + m], fma(pi[NB + m], pj[m], fma(pi[m], pj[m], -ph)));
            const float2 sum = ffTwoSum(hi, -ph);
            hi = sum.x;
            lo += sum.y - pl;
        }
        sA[index] = ffQuickTwoSum(hi, lo);
    }
}

// solves Rx * x = rx using blocked Cholesky decomposition in local memory
__kernel __attribute__((reqd_work_group_size(WG_SIZE, 1, 1))) void me_solve_system(__global const ulong* restrict system, __global ulong* restrict shiftSums,
    __global ulong* restrict embedSums, __global float* restrict X, __global int* restrict stopFlag)
{
    __local float2 sSystem[SYSTEM_SIZE];
    __local float2* sA = sSystem;
    __local float2* sB = sSystem + PACKED_SIZE;
    __local float2 sInv[NEIGHB_SIZE];
    __local float4 sPanelStorage[PANEL_SIZE > 0 ? PANEL_SIZE / 4 : 1];
    __local float* sPanel = (__local float*)sPanelStorage;
    __local float2 sL[NB * NB];
    __local float2 sPivot[NB];
    __local float2 sY[NB];
    __local float2 sX[NEIGHB_SIZE];
    const int lid = get_local_id(0);
    for (int i = lid; i < SYSTEM_SIZE; i += WG_SIZE)
        sSystem[i] = ffFromUlong(system[i]);
    for (int i = lid; i < SHIFT_SUMS_SIZE; i += WG_SIZE)
        shiftSums[i] = 0;
    if (lid < 2)
        embedSums[lid] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int k0 = 0; k0 < NEIGHB_SIZE; k0 += NB) {
        float2 a[ROWS_PER_ITEM][NB];
        float2 b[ROWS_PER_ITEM];
        #pragma unroll
        for (int m = 0; m < ROWS_PER_ITEM; m++) {
            const int row = k0 + lid + (m * WG_SIZE);
            const bool valid = row < NEIGHB_SIZE;
            b[m] = valid ? sB[row] : (float2)(0.0f);
            #pragma unroll
            for (int j = 0; j < NB; j++)
                a[m][j] = valid && (row >= k0 + NB || j <= row - k0) ? sA[packedIndex(row, k0 + j)] : (float2)(0.0f);
        }
        #pragma unroll
        for (int k = 0; k < NB; k++) {
            const float2 pivot = k == 0 ? sA[packedIndex(k0, k0)] : sPivot[k];
            if (!(pivot.x > 1e-3f)) { // exit early if matrix not positive definite
                if (lid == 0)
                    *stopFlag = 1;
                return;
            }
            const float2 inv = ffRsqrt(pivot);
            float2 l[ROWS_PER_ITEM];
            #pragma unroll
            for (int m = 0; m < ROWS_PER_ITEM; m++) {
                const int row = k0 + lid + (m * WG_SIZE);
                // scale panel entries by inverse pivot square root
                l[m] = ffMul(a[m][k], inv);
                if (row == k0 + k) {
                    const float2 y = ffMul(b[m], inv);
                    sY[k] = y;
                    b[m] = y;
                }
                if (row > k0 + k && row < k0 + NB)
                    sL[(k * NB) + (row - k0)] = l[m];
                if (k + 1 < NB && row == k0 + k + 1)
                    sPivot[k + 1] = ffFnma(l[m], l[m], a[m][k + 1]);
                a[m][k] = l[m];
            }
            if (lid == 0)
                sInv[k0 + k] = inv;
            barrier(CLK_LOCAL_MEM_FENCE);
            const float2 yk = sY[k];
            #pragma unroll
            for (int m = 0; m < ROWS_PER_ITEM; m++) {
                const int row = k0 + lid + (m * WG_SIZE);
                if (row > k0 + k && row < NEIGHB_SIZE) {
                    #pragma unroll
                    for (int j = k + 1; j < NB; j++)
                        a[m][j] = ffFnma(l[m], sL[(k * NB) + j], a[m][j]);
                    b[m] = ffFnma(l[m], yk, b[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < ROWS_PER_ITEM; m++) {
            const int row = k0 + lid + (m * WG_SIZE);
            if (row < NEIGHB_SIZE) {
                #pragma unroll
                for (int j = 0; j < NB; j++)
                    if (row >= k0 + NB || j <= row - k0)
                        sA[packedIndex(row, k0 + j)] = a[m][j];
                sB[row] = b[m];
                if (row >= k0 + NB) {
                    __local float* panelRow = sPanel + ((row - k0 - NB) * PANEL_STRIDE);
                    #pragma unroll
                    for (int j = 0; j < NB; j++) {
                        panelRow[j] = a[m][j].x;
                        panelRow[NB + j] = a[m][j].y;
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (k0 + NB < NEIGHB_SIZE) {
            choleskyTrailingUpdate(sA, sPanel, k0);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    // backward substitution L^T * x = y across work-items
    float2 y[ROWS_PER_ITEM];
    #pragma unroll
    for (int m = 0; m < ROWS_PER_ITEM; m++) {
        const int i = lid + (m * WG_SIZE);
        y[m] = i < NEIGHB_SIZE ? sB[i] : (float2)(0.0f);
        if (i == NEIGHB_SIZE - 1)
            sX[i] = ffMul(y[m], sInv[i]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = NEIGHB_SIZE - 1; k > 0; k--) {
        const float2 xk = sX[k];
        #pragma unroll
        for (int m = 0; m < ROWS_PER_ITEM; m++) {
            const int i = lid + (m * WG_SIZE);
            if (i < k) {
                y[m] = ffFnma(sA[packedIndex(k, i)], xk, y[m]);
                if (i == k - 1)
                    sX[i] = ffMul(y[m], sInv[i]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = lid; i < NEIGHB_SIZE; i += WG_SIZE)
        X[coefficientIndex(i)] = ffToFloat(sX[i]);
    if (lid == 0)
        *stopFlag = 0;
}

// the float-float code ends here: kernels added below get the default contraction (a * b + c may become one fma)
#pragma OPENCL FP_CONTRACT ON

)CLC";
