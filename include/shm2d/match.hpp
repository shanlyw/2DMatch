#pragma once
#include <cstddef>
#include <memory>
#include <vector>

#if defined(_WIN32) && defined(SHM2D_BUILD_DLL)
#  define SHM2D_API __declspec(dllexport)
#elif defined(_WIN32) && defined(SHM2D_USE_DLL)
#  define SHM2D_API __declspec(dllimport)
#else
#  define SHM2D_API
#endif

namespace shm2d {
enum class Engine { ShmfEnhanced = 1 };
enum class Status { Ok, InvalidArgument, UnsupportedOption, ExecutionFailed };
enum class PixelFormat { Bgr8 = 0, Gray8 = 1 };

struct ImageView {
    const unsigned char* data = nullptr;
    int width = 0, height = 0;
    std::size_t stride_bytes = 0;
    PixelFormat pixel_format = PixelFormat::Gray8;
};
struct MutableImageView {
    unsigned char* data = nullptr;
    int width = 0, height = 0;
    std::size_t stride_bytes = 0;
    PixelFormat pixel_format = PixelFormat::Bgr8;
};
struct Rect {
    int x, y; ///< 矩形左上角在源图中的像素坐标。 Top-left pixel in the source image.
    int width, height; ///< 矩形宽高，单位为像素，均须大于零。 Positive size in pixels.
};
struct Range {
    double min, max; ///< 区间下限和上限，均包含端点。 Lower and upper bounds, inclusive.
};
struct ModelOptions {
    const Rect* template_roi = nullptr;
    double edge_low = 40;
    double edge_high = 120;
    double min_contour_length = 0;
};
struct MatchOptions {
    Range angle_range_deg{-180, 180};
    double min_score = .8;
    double max_overlap = .5;
    std::size_t max_results = 0;
    bool angle_dedup = true;
    double dedup_angle_deg = 30;
    bool use_polarity = true;
};
struct Detection {
    double x, y; ///< 裁剪模板中心（宽/2，高/2）在场景中的像素坐标。 Scene pixel coordinates of the cropped template center (W/2, H/2).
    double angle_deg; ///< 图像坐标系下的顺时针旋转角度，单位为度。 Clockwise rotation in image coordinates, in degrees.
    double scale; ///< 相对于训练模板的尺度比例。 Size relative to the template.
    double score; ///< 最终匹配得分。 Final match score.
};
struct MatchResult {
    Status status = Status::ExecutionFailed;
    Engine used_engine = Engine::ShmfEnhanced;
    std::vector<Detection> detections;
};

// 同一模型实例上的调用串行执行。 Calls on one model serialize.
class Model {
public:
    SHM2D_API Model();
    SHM2D_API ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    SHM2D_API Status Build(ImageView image, const ModelOptions& options = {});

    SHM2D_API MatchResult Match(ImageView image, const MatchOptions& options = {});

    SHM2D_API Status DrawTemplate(MutableImageView canvas);

    SHM2D_API Status DrawResults(MutableImageView canvas, const std::vector<Detection>& detections);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // shm2d 命名空间。 namespace shm2d
