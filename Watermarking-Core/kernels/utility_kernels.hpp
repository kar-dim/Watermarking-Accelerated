#pragma once
#include <string>

/*!
 *  \brief  OpenCL kernel source code for planar buffer transposes, RGB-to-gray conversions, and parallel reductions
 *  \author Dimitris Karatzas
 */

inline const std::string utilityKernels = R"CLC(

// coalesced 32x32 tiled transpose: column-major uchar to row-major uchar, multi-channel via z-dimension
__kernel void col_major_to_row_major_u8(
    const __global uchar* restrict src,
    __global uchar* restrict dst,
    const int width,
    const int height)
{
    __local uchar tile[32][33];
    const int planeOffset = get_global_id(2) * width * height;
    const int col = get_group_id(0) * 32 + get_local_id(1);
    const int row = get_group_id(1) * 32 + get_local_id(0);
    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        if ((col + i) < width && row < height)
            tile[get_local_id(0)][get_local_id(1) + i] = src[planeOffset + (col + i) * height + row];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int outRow = get_group_id(1) * 32 + get_local_id(1);
    const int outCol = get_group_id(0) * 32 + get_local_id(0);
    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        if ((outRow + i) < height && outCol < width)
            dst[planeOffset + (outRow + i) * width + outCol] = tile[get_local_id(1) + i][get_local_id(0)];
    }
}

// coalesced 32x32 tiled transpose: column-major planar uchar (1 or 3 channels) to row-major interleaved uchar (display layout)
__kernel void col_major_to_interleaved_u8(
    const __global uchar* restrict src,
    __global uchar* restrict dst,
    const int width,
    const int height,
    const int channels)
{
    __local uchar tile[3][32][33];
    const int planeSize = width * height;
    const int tileCol = get_group_id(0) * 32;
    const int tileRow = get_group_id(1) * 32;
    const int col = tileCol + get_local_id(1);
    const int row = tileRow + get_local_id(0);
    for (int channel = 0; channel < channels; channel++) {
        #pragma unroll
        for (int i = 0; i < 32; i += 8) {
            if ((col + i) < width && row < height)
                tile[channel][get_local_id(1) + i][get_local_id(0)] = src[channel * planeSize + (col + i) * height + row];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // pixels of a tile row are contiguous in output, consecutive work-items write consecutive bytes
    const int rowBytes = min(32, width - tileCol) * channels;
    for (int i = get_local_id(1); i < 32 && (tileRow + i) < height; i += 8) {
        __global uchar* output = dst + ((tileRow + i) * width + tileCol) * channels;
        for (int byte = get_local_id(0); byte < rowBytes; byte += 32)
            output[byte] = channels == 1 ? tile[0][byte][i] : tile[byte % channels][byte / channels][i];
    }
}

// coalesced 32x32 tiled transpose: row-major uchar (with pitch) to column-major float
__kernel void pitched_to_float(
    const __global uchar* restrict input,
    __global float* restrict output,
    const int width,
    const int height,
    const int pitch)
{
    __local float tile[32][33];
    const int x = get_group_id(0) * 32 + get_local_id(0);
    const int y = get_group_id(1) * 32 + get_local_id(1);
    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        if (x < width && (y + i) < height)
            tile[get_local_id(1) + i][get_local_id(0)] = (float)input[(y + i) * pitch + x];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int dstX = get_group_id(1) * 32 + get_local_id(0);
    const int dstY = get_group_id(0) * 32 + get_local_id(1);
    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        if (dstX < height && (dstY + i) < width)
            output[(dstY + i) * height + dstX] = tile[get_local_id(0)][get_local_id(1) + i];
    }
}

__kernel void deinterlace_plane(
    const __global uchar* restrict input,
    __global uchar* restrict output,
    const int offset,
    const int width,
    const int height,
    const int rebuiltParity)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height)
        return;
    const int position = offset + y * width + x;
    const int woven = input[position];
    const bool hasAbove = y > 0;
    const bool hasBelow = y + 1 < height;
    if ((y & 1) != rebuiltParity || (!hasAbove && !hasBelow)) {
        output[position] = (uchar)woven;
        return;
    }
    if (!hasAbove || !hasBelow) {
        output[position] = input[hasAbove ? position - width : position + width];
        return;
    }
    const __global uchar* above = input + offset + (y - 1) * width;
    const __global uchar* below = input + offset + (y + 1) * width;
    const int straightAbove = above[x];
    const int straightBelow = below[x];
    const int overshoot = max(min(straightAbove, straightBelow) - woven, woven - max(straightAbove, straightBelow));
    const int weight = clamp(overshoot - 4, 0, 8);
    if (weight == 0) {
        output[position] = (uchar)woven;
        return;
    }
    // the direction in which the two kept rows agree
    int bestCost = INT_MAX;
    int spatialSum = 0;
    for (int slant = -2; slant <= 2; slant++) {
        int cost = 6 * (slant < 0 ? -slant : slant);
        for (int tap = -1; tap <= 1; tap++) {
            const int difference = (int)above[clamp(x + slant + tap, 0, width - 1)] - (int)below[clamp(x - slant + tap, 0, width - 1)];
            cost += difference < 0 ? -difference : difference;
        }
        if (cost < bestCost) {
            bestCost = cost;
            spatialSum = (int)above[clamp(x + slant, 0, width - 1)] + (int)below[clamp(x - slant, 0, width - 1)];
        }
    }
    output[position] = (uchar)((16 * woven + (spatialSum - 2 * woven) * weight + 8) >> 4);
}

// uint8 col-major (1 or 3 channel) to float col-major grayscale, with optional RGB weighting
__kernel void u8_to_float_gray(
    const __global uchar* restrict input,
    __global float* restrict output,
    const int planeSize,
    const int numChannels)
{
    const int stride = get_global_size(0);
    for (int i = get_global_id(0); i < planeSize; i += stride) {
        if (numChannels == 3)
            output[i] = (float)input[i] * K_LUMA_R + (float)input[i + planeSize] * K_LUMA_G + (float)input[i + 2 * planeSize] * K_LUMA_B;
        else
            output[i] = (float)input[i];
    }
}

// the source pixel (row-major, as stored in the file) of the displayed pixel (x, y) for the EXIF orientations 1-8, the transforms of rotate() in utils.cpp
static inline int2 orientedSource(const int x, const int y, const int srcWidth, const int srcHeight, const int orientation) {
    switch (orientation) {
    case 2: return (int2)(srcWidth - 1 - x, y);
    case 3: return (int2)(srcWidth - 1 - x, srcHeight - 1 - y);
    case 4: return (int2)(x, srcHeight - 1 - y);
    case 5: return (int2)(y, x);
    case 6: return (int2)(y, srcHeight - 1 - x);
    case 7: return (int2)(srcWidth - 1 - y, srcHeight - 1 - x);
    case 8: return (int2)(srcWidth - 1 - y, x);
    default: return (int2)(x, y);
    }
}

// image upload: row-major planar uchar (1 or 3 channels, CImg layout) -> the displayed image (EXIF orientation 1-8): column-major planar uchar RGB (RGB only),
// column-major float luma and, when display is not null, the row-major interleaved uchar pixels (the original image preview). One coalesced tiled pass
__kernel void orient_row_major_to_col_major(
    const __global uchar* restrict src,
    __global uchar* restrict rgbDst,
    __global float* restrict grayDst,
    __global uchar* restrict display,
    const int srcWidth,
    const int srcHeight,
    const int channels,
    const int orientation)
{
    __local uchar tile[3][32][33];
    const bool swapAxes = orientation >= 5;
    const int width = swapAxes ? srcHeight : srcWidth;
    const int height = swapAxes ? srcWidth : srcHeight;
    const int tileCol = get_group_id(0) * 32;
    const int tileRow = get_group_id(1) * 32;
    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    // the source pixels of a 32x32 displayed tile are a 32x32 square too, loaded with coalesced reads along the source rows (4 rows per work-item)
    const int2 first = orientedSource(tileCol, tileRow, srcWidth, srcHeight, orientation);
    const int2 last = orientedSource(tileCol + 31, tileRow + 31, srcWidth, srcHeight, orientation);
    const int srcCol0 = min(first.x, last.x);
    const int srcRow0 = min(first.y, last.y);
    const int srcCol = srcCol0 + lx;
    const int srcPlaneSize = srcWidth * srcHeight;
    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        const int srcRow = srcRow0 + ly + i;
        if (srcCol >= 0 && srcCol < srcWidth && srcRow >= 0 && srcRow < srcHeight) {
            const int srcIdx = srcRow * srcWidth + srcCol;
            if (channels == 3) {
                const uchar r = src[srcIdx];
                const uchar g = src[srcPlaneSize + srcIdx];
                const uchar b = src[2 * srcPlaneSize + srcIdx];
                tile[0][ly + i][lx] = r;
                tile[1][ly + i][lx] = g;
                tile[2][ly + i][lx] = b;
            } else {
                tile[0][ly + i][lx] = src[srcIdx];
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // inside a tile every orientation is a swap of the axes and/or a mirror of each axis: (x, y) in the displayed tile -> (column, row) in the source tile
    const int mirrorX = orientation == 2 || orientation == 3 || orientation == 7 || orientation == 8 ? 31 : 0;
    const int mirrorY = orientation == 3 || orientation == 4 || orientation == 6 || orientation == 7 ? 31 : 0;
    // column-major planes and luma: coalesced writes along the displayed columns
    const int planeSize = width * height;
    const int row = tileRow + lx;
    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        const int x = ly + i;
        const int col = tileCol + x;
        if (row < height && col < width) {
            const int tileX = (swapAxes ? lx : x) ^ mirrorX;
            const int tileY = (swapAxes ? x : lx) ^ mirrorY;
            const int idx = col * height + row;
            if (channels == 3) {
                const uchar r = tile[0][tileY][tileX];
                const uchar g = tile[1][tileY][tileX];
                const uchar b = tile[2][tileY][tileX];
                if (rgbDst) {
                    rgbDst[idx] = r;
                    rgbDst[planeSize + idx] = g;
                    rgbDst[2 * planeSize + idx] = b;
                }
                grayDst[idx] = (float)r * K_LUMA_R + (float)g * K_LUMA_G + (float)b * K_LUMA_B;
            } else {
                grayDst[idx] = (float)tile[0][tileY][tileX];
            }
        }
    }
    // the displayed pixels, row-major interleaved: coalesced writes along the displayed rows
    if (display) {
        const bool rgb = channels == 3;
        const int rowBytes = min(32, width - tileCol) * channels;
        for (int y = ly; y < 32 && (tileRow + y) < height; y += 8) {
            __global uchar* output = display + ((tileRow + y) * width + tileCol) * channels;
            for (int byte = lx; byte < rowBytes; byte += 32) {
                const int x = rgb ? byte / 3 : byte;
                output[byte] = tile[byte - x * channels][(swapAxes ? x : y) ^ mirrorY][(swapAxes ? y : x) ^ mirrorX];
            }
        }
    }
}

)CLC";
