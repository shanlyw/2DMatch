#include "shf/gray.hpp"

#include <opencv2/imgproc.hpp>

namespace SHF {

PixelFormat DetectPixelFormat(const cv::Mat& src) {
  if (src.empty()) return PixelFormat::Unsupported;
  if (src.type() == CV_8UC1) return PixelFormat::Gray8;
  if (src.type() == CV_8UC3) return PixelFormat::Bgr8;
  if (src.type() == CV_8UC4) return PixelFormat::Bgra8;
  return PixelFormat::Unsupported;
}

Status ToGray8(const cv::Mat& src, cv::Mat& gray8) {
  gray8.release();
  if (src.empty()) return Status::InvalidInput;
  switch (DetectPixelFormat(src)) {
    case PixelFormat::Gray8:
      src.copyTo(gray8);
      return Status::Ok;
    case PixelFormat::Bgr8:
      cv::cvtColor(src, gray8, cv::COLOR_BGR2GRAY);
      return Status::Ok;
    case PixelFormat::Bgra8:
      cv::cvtColor(src, gray8, cv::COLOR_BGRA2GRAY);
      return Status::Ok;
    default:
      return Status::InvalidInput;
  }
}

}  // namespace SHF
