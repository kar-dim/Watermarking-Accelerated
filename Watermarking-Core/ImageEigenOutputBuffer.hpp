#pragma once
#include "Eigen/Core"
#include "eigen_rgb_array.hpp"
#include <algorithm>
#include <cstdint>
#include <utility>
#include <variant>

/*!
 *  \brief  Holds either Eigen array or Eigen RGB array using std::variant
 *  \author Dimitris Karatzas
 */
class ImageEigenOutputBuffer {
  private:
    using Gray8Buffer = Eigen::Array<uint8_t, Eigen::Dynamic, Eigen::Dynamic>;

    std::variant<std::monostate, Gray8Buffer, EigenArrayU8RGB> data;

  public:
    ImageEigenOutputBuffer() = default;
    ImageEigenOutputBuffer(const Gray8Buffer& gray) : data(gray) {}
    ImageEigenOutputBuffer(const EigenArrayU8RGB& rgb) : data(rgb) {}
    ImageEigenOutputBuffer(Gray8Buffer&& gray) noexcept : data(std::move(gray)) {}
    ImageEigenOutputBuffer(EigenArrayU8RGB&& rgb) noexcept : data(std::move(rgb)) {}

    bool isRGB() const { return std::holds_alternative<EigenArrayU8RGB>(data); }
    bool matches(const int rows, const int cols, const bool rgb) const {
        if (rgb) {
            if (!isRGB())
                return false;
            const auto& channels = getRGB();
            return channels[0].rows() == rows && channels[0].cols() == cols;
        }
        if (!std::holds_alternative<Gray8Buffer>(data))
            return false;
        return getGray().rows() == rows && getGray().cols() == cols;
    }
    // reuses the memory when it holds as many pixels, false keeps the old shape
    bool reshape(const int rows, const int cols, const bool rgb) {
        const auto fits = [&](const Gray8Buffer& plane) { return plane.size() == static_cast<Eigen::Index>(rows) * cols; };
        if (rgb ? !isRGB() || !std::ranges::all_of(getRGB(), fits) : !std::holds_alternative<Gray8Buffer>(data) || !fits(getGray()))
            return false;
        if (!rgb)
            getGray().resize(rows, cols);
        else
            for (auto& plane : getRGB())
                plane.resize(rows, cols);
        return true;
    }
    const Gray8Buffer& getGray() const { return std::get<Gray8Buffer>(data); }
    const EigenArrayU8RGB& getRGB() const { return std::get<EigenArrayU8RGB>(data); }
    Gray8Buffer& getGray() { return std::get<Gray8Buffer>(data); }
    EigenArrayU8RGB& getRGB() { return std::get<EigenArrayU8RGB>(data); }
};
