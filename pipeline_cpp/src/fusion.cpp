#include "terrain.hpp"

#include <chrono>
#include <cmath>
#include <map>
#include <stdexcept>
#include <tuple>

namespace terrain {

Fused fuse(const Cloud& cloud, const Image& rgb, const Calibration& cal, Segmenter& segmenter,
           bool keep_mask) {
    using Clock = std::chrono::steady_clock;
    const auto begin = Clock::now();
    const auto ms = [](auto from, auto to) {
        return std::chrono::duration<double, std::milli>(to - from).count();
    };
    if (rgb.width != cal.width || rgb.height != cal.height || rgb.width <= 0 || rgb.height <= 0
        || rgb.rgb.size() != static_cast<std::size_t>(rgb.width) * rgb.height * 3)
        throw std::runtime_error("Imagen incompatible con la calibracion");

    const auto image_pixels = rgb.rgb.size() / 3;
    const auto no_point = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> owner(image_pixels, no_point);
    std::vector<std::size_t> observed_pixels;
    const auto camera_from_lidar = cal.lidar_from_camera.inverse();
    const auto [fx, fy, cx, cy] = cal.intrinsics;
    const auto [k1, k2, p1, p2, k3] = cal.distortion;
    for (std::size_t i = 0; i < cloud.size(); ++i) {
        const Vec p = camera_from_lidar * cloud[i].cast<double>();
        if (!(p.z() > 0)) continue;
        const double x = p.x() / p.z(), y = p.y() / p.z();
        if (std::abs(x) >= cal.normalized_limit[0] || std::abs(y) >= cal.normalized_limit[1]) continue;
        const double x2 = x * x, y2 = y * y, r2 = x2 + y2;
        const double radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3));
        const double u = fx * (x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x2)) + cx;
        const double v = fy * (y * radial + p1 * (r2 + 2 * y2) + 2 * p2 * x * y) + cy;
        if (!(u >= 0 && u < rgb.width - .5 && v >= 0 && v < rgb.height - .5)) continue;
        const auto pixel = static_cast<std::size_t>(std::lround(v)) * rgb.width + std::lround(u);
        if (owner[pixel] == no_point) {
            observed_pixels.push_back(pixel);
            owner[pixel] = i;
        } else if (p.z() < (camera_from_lidar * cloud[owner[pixel]].cast<double>()).z()) {
            owner[pixel] = i;
        }
    }

    Fused result;
    result.labels.assign(cloud.size(), unknown);
    const auto before_inference = Clock::now();
    auto mask = segmenter.predict(rgb);
    const auto after_inference = Clock::now();
    if (mask.size() != image_pixels) throw std::runtime_error("Mascara incompatible con RGB");
    const auto class_count = segmenter.classes().size();
    for (const auto pixel : observed_pixels) {
        if (mask[pixel] == unknown) continue;
        if (mask[pixel] >= class_count) throw std::runtime_error("ID fuera de la ontologia");
        result.labels[owner[pixel]] = mask[pixel];
        ++result.classified;
    }
    result.prepare_ms = ms(begin, before_inference);
    result.inference_ms = ms(before_inference, after_inference);
    result.label_ms = ms(after_inference, Clock::now());
    if (keep_mask) result.image_labels.swap(mask);
    return result;
}

struct VoxelMap::State {
    struct Cell {
        Vec sum = Vec::Zero();
        std::size_t total = 0;
        std::vector<std::pair<std::uint8_t, std::size_t>> votes;
    };
    double size;
    std::map<std::tuple<std::int64_t, std::int64_t, std::int64_t>, Cell> cells;
};

VoxelMap::VoxelMap(double size) : state_(std::make_unique<State>()) {
    if (!std::isfinite(size) || size <= 0) throw std::runtime_error("Tamano de voxel invalido");
    state_->size = size;
}
VoxelMap::~VoxelMap() = default;

void VoxelMap::add(const LabeledPoint& p) {
    const Vec index = (p.point.cast<double>() / state_->size).array().floor();
    if (!index.allFinite() || index.cwiseAbs().maxCoeff() >= 9e18)
        throw std::runtime_error("Indice de voxel fuera de rango");
    const auto key = index.cast<std::int64_t>().eval();
    auto& cell = state_->cells[{key.x(), key.y(), key.z()}];
    cell.sum += p.point.cast<double>();
    ++cell.total;
    if (p.label == unknown) return;
    for (auto& vote : cell.votes) {
        if (vote.first == p.label) {
            ++vote.second;
            return;
        }
    }
    cell.votes.emplace_back(p.label, 1);
}

std::vector<LabeledPoint> VoxelMap::finish() const {
    std::vector<LabeledPoint> result;
    result.reserve(state_->cells.size());
    for (const auto& item : state_->cells) {
        const auto& cell = item.second;
        std::uint8_t label = unknown;
        std::size_t best = 0;
        for (const auto& [candidate, count] : cell.votes) {
            if (count > best) {
                label = candidate;
                best = count;
            } else if (count == best) {
                label = unknown;
            }
        }
        result.push_back({(cell.sum / static_cast<double>(cell.total)).cast<float>(), label});
    }
    return result;
}
}
