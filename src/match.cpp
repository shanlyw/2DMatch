#include <shm2d/match.hpp>
#include "engines/ShmfModel.h"
#include "OverlapFilter.h"
#include <cmath>
#include <functional>
#include <mutex>
#include <opencv2/imgproc.hpp>
#include "shf/contour_graph.hpp"
#include <limits>
#include <algorithm>


namespace shm2d {
namespace {
bool valid(ImageView im) {
    return im.data && im.width > 0 && im.height > 0 && im.pixel_format == PixelFormat::Gray8 &&
           im.stride_bytes >= static_cast<std::size_t>(im.width);
}
cv::Mat view(ImageView im) {
    return cv::Mat(im.height, im.width, CV_8UC1, const_cast<unsigned char*>(im.data), im.stride_bytes);
}
using ContourPaths = std::vector<std::vector<cv::Point>>;

ContourPaths traceTemplate(const cv::Mat& image, const ModelOptions& options) {
    cv::Mat blurred, edges;
    cv::GaussianBlur(image, blurred, {5, 5}, 1.5);
    cv::Canny(blurred, edges, options.edge_low, options.edge_high, 3, true);
    if (options.min_contour_length > 0) {
        auto graph = SHF::BuildContourGraph(edges);
        SHF::FilterByArcLength(graph, options.min_contour_length);
        for (const auto& component : graph.components)
            if (!component.kept)
                for (const auto& pixel : component.pixels)
                    edges.at<unsigned char>(pixel.y, pixel.x) = 0;
    }
    ContourPaths paths;
    cv::findContours(edges, paths, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
    return paths;
}

bool valid(Range range) {
    return std::isfinite(range.min) && std::isfinite(range.max) && range.min <= range.max;
}
}

struct Model::Impl {
    std::mutex mutex;
    cv::Mat image;
    ContourPaths contour;
    std::unique_ptr<ShmfModel> shmf;
};

Model::Model() : impl_(std::make_unique<Impl>()) {}
Model::~Model() = default;

Status Model::Build(ImageView image, const ModelOptions& options) {
    if (!valid(image))
        return Status::InvalidArgument;
    if (!std::isfinite(options.edge_low) || !std::isfinite(options.edge_high) ||
        !std::isfinite(options.min_contour_length) || options.edge_low < 0 ||
        options.edge_high <= options.edge_low || options.min_contour_length < 0)
        return Status::InvalidArgument;
    Rect roi{0, 0, image.width, image.height};
    if (options.template_roi) roi = *options.template_roi;
    if (roi.x < 0 || roi.y < 0 || roi.width <= 0 || roi.height <= 0 ||
        roi.x > image.width - roi.width || roi.y > image.height - roi.height)
        return Status::InvalidArgument;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    try {
        auto owned = view(image)(cv::Rect(roi.x, roi.y, roi.width, roi.height)).clone();
        std::unique_ptr<ShmfModel> shmf;
        auto contour = traceTemplate(owned, options);
        if (true) {
            shmf = std::make_unique<ShmfModel>();
            shmf->build(owned, options);
        }
        impl_->contour = std::move(contour);
        impl_->image = std::move(owned);
        impl_->shmf = std::move(shmf);
        return Status::Ok;
    } catch (...) {
        return Status::ExecutionFailed;
    }
}

MatchResult Model::Match(ImageView image, const MatchOptions& o) {
    if (!valid(image) || !valid(o.angle_range_deg) ||
        o.angle_range_deg.min < -180 || o.angle_range_deg.max > 180 ||
        o.angle_range_deg.max <= o.angle_range_deg.min ||
        static_cast<float>(o.angle_range_deg.max) <= static_cast<float>(o.angle_range_deg.min) ||
        o.angle_range_deg.max - o.angle_range_deg.min > 360 ||
        !(o.min_score >= 0 && o.min_score <= 1) || !(o.max_overlap >= 0 && o.max_overlap < 1) ||
        !(o.dedup_angle_deg >= 0 && o.dedup_angle_deg <= 180) )
        return {Status::InvalidArgument};
    constexpr bool fixed = true;
    constexpr Engine engine = Engine::ShmfEnhanced;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->image.empty()) return {Status::InvalidArgument};
    try {
        const auto searchOnce = [&](const cv::Mat& scene) -> std::vector<DemoDetection> {
            {
                DemoOptions options;
                options.l2 = true;
                options.retryIfEmpty = !fixed;
                options.overlapLimit = o.max_overlap;
                options.overlapAngle = o.angle_dedup ? o.dedup_angle_deg : 180;
                options.minScore = o.min_score;
                options.angleMin = o.angle_range_deg.min;
                options.angleMax = o.angle_range_deg.max;
                options.minScale = 1.0;
                options.maxScale = 1.0;
                return impl_->shmf->match(scene, options).detections;
            }
        };
        if (!impl_->shmf) return {Status::InvalidArgument, engine};
        const auto scene = view(image);
        auto found = searchOnce(scene);
        if (!o.use_polarity) {
            cv::Mat reversed;
            cv::bitwise_not(scene, reversed);
            auto other = searchOnce(reversed);
            found.insert(found.end(), other.begin(), other.end());
            std::stable_sort(found.begin(), found.end(), [](const auto& a, const auto& b) {
                return a.score > b.score;
            });
            demo_overlap::apply(found, demo_overlap::footprint(impl_->image),
                                o.max_overlap, 360, o.angle_dedup ? o.dedup_angle_deg : 180);
        }
        if (o.max_results && found.size() > o.max_results) found.resize(o.max_results);
        MatchResult result{Status::Ok, engine, {}};
        result.detections.reserve(found.size());
        for (const auto& p : found) result.detections.push_back({p.x, p.y, p.angle, p.scale, p.score});
        return result;
    } catch (...) {
        return {Status::ExecutionFailed, engine};
    }
}
namespace {
bool validCanvas(MutableImageView im) {
    return im.data && im.width > 0 && im.height > 0 && im.pixel_format == PixelFormat::Bgr8 &&
           im.stride_bytes >= static_cast<std::size_t>(im.width) * 3;
}

void drawContour(cv::Mat& canvas, const ContourPaths& paths, cv::Size templateSize, const Detection& pose) {
    const double angle = std::remainder(pose.angle_deg, 360.) * CV_PI / 180.;
    const double scale = std::min(pose.scale, 1e12);
    const double c = scale * std::cos(angle), s = scale * std::sin(angle);
    const double centerX = templateSize.width*.5, centerY = templateSize.height*.5;
    const cv::Scalar color(0, 255, 0);
    // OpenCV clips paths at the scene boundary. Bound coordinates before converting to fixed point.
    constexpr int shift = 4;
    constexpr double limit = std::numeric_limits<int>::max() / 32.;
    auto fixed = [limit](double value) { return cvRound(std::clamp(value, -limit, limit) * 16); };
    std::vector<cv::Point> points;
    for (const auto& path : paths) {
        points.clear();
        points.reserve(path.size());
        for (const auto& p : path) {
            const double x = p.x-centerX, y = p.y-centerY;
            points.emplace_back(fixed(pose.x+c*x-s*y), fixed(pose.y+s*x+c*y));
        }
        if (points.size() == 1) cv::circle(canvas, points.front(), 0, color, 1, cv::LINE_AA, shift);
        else if (!points.empty()) {
            const cv::Point* data = points.data();
            const int count = static_cast<int>(points.size());
            cv::polylines(canvas, &data, &count, 1, true, color, 1, cv::LINE_AA, shift);
        }
    }
}
}

Status Model::DrawTemplate(MutableImageView canvas) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!validCanvas(canvas) || impl_->image.empty() ||
        canvas.width != impl_->image.cols || canvas.height != impl_->image.rows)
        return Status::InvalidArgument;
    try {
        cv::Mat image(canvas.height, canvas.width, CV_8UC3, canvas.data, canvas.stride_bytes);
        drawContour(image, impl_->contour, impl_->image.size(), {canvas.width*.5, canvas.height*.5, 0, 1, 0});
        return Status::Ok;
    } catch (...) {
        return Status::ExecutionFailed;
    }
}

Status Model::DrawResults(MutableImageView canvas, const std::vector<Detection>& detections) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!validCanvas(canvas) || impl_->image.empty()) return Status::InvalidArgument;
    for (const auto& pose : detections)
        if (!std::isfinite(pose.x) || !std::isfinite(pose.y) || !std::isfinite(pose.angle_deg) ||
            !std::isfinite(pose.scale) || pose.scale <= 0) return Status::InvalidArgument;
    try {
        cv::Mat image(canvas.height, canvas.width, CV_8UC3, canvas.data, canvas.stride_bytes);
        for (const auto& pose : detections) drawContour(image, impl_->contour, impl_->image.size(), pose);
        return Status::Ok;
    } catch (...) {
        return Status::ExecutionFailed;
    }
}
} // namespace shm2d



