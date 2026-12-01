#pragma once

#include "shf/types.hpp"

#include <opencv2/core.hpp>

namespace SHF {

PixelFormat DetectPixelFormat(const cv::Mat& src);

// Train/search share the same conversion. Unsupported -> empty + InvalidInput.
Status ToGray8(const cv::Mat& src, cv::Mat& gray8);

}  // namespace SHF
