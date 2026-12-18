#pragma once

#include <Eigen/Geometry>
#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace terrain {
namespace fs = std::filesystem;
using Stamp = std::int64_t;
using Vec = Eigen::Vector3d;
using Pose = Eigen::Isometry3d;
using Cloud = std::vector<Eigen::Vector3f>;
constexpr std::uint8_t unknown = 255;

struct Image {
    int width, height;
    std::vector<std::uint8_t> rgb;
};

struct Calibration {
    int width, height;
    std::array<double, 4> intrinsics;
    std::array<double, 5> distortion;
    std::array<double, 2> normalized_limit;
    Pose lidar_from_camera, imu_from_lidar;
};

struct Capture {
    Stamp lidar_time, image_time;
    fs::path lidar, image;
};

struct Imu {
    Stamp time;
    Vec acceleration, angular;
};

struct Fix {
    Stamp time;
    Vec enu;
    double sigma_horizontal;
};

// For hardware adapters the same in-memory Cloud, Image, Imu and Fix types apply.
struct Replay {
    std::vector<Capture> captures;
    std::vector<Imu> imu;
    std::vector<Fix> fixes;
};

Replay read_replay(const fs::path& root, double max_difference_ms);
Calibration read_calibration(const fs::path& path);
Cloud read_cloud(const fs::path& path);
Image read_image(const fs::path& path);

struct SemanticClass {
    std::string name;
    std::array<std::uint8_t, 3> rgb;
};

class Segmenter {
public:
    virtual ~Segmenter() = default;
    virtual std::vector<std::uint8_t> predict(const Image& image) = 0;
    virtual std::string model_id() const = 0;
    virtual const std::vector<SemanticClass>& classes() const = 0;
};

std::unique_ptr<Segmenter> load_segmenter(const fs::path& path, const std::string& device);

struct Fused {
    std::vector<std::uint8_t> labels;
    std::size_t classified = 0;
    double prepare_ms = 0, inference_ms = 0, label_ms = 0;
    std::vector<std::uint8_t> image_labels;
};

Fused fuse(const Cloud& cloud, const Image& rgb, const Calibration& calibration,
           Segmenter& segmenter, bool keep_mask = false);

struct Registration {
    Pose map_from_imu = Pose::Identity();
    double rmse = std::numeric_limits<double>::quiet_NaN();
    double overlap = 0;
    bool accepted = false;
};

class Slam {
public:
    Slam();
    ~Slam();
    Registration add(const Cloud& cloud, const Calibration& calibration, Stamp time,
                     const std::vector<Imu>& imu);
private:
    struct State;
    std::unique_ptr<State> state_;
};

struct GpsOptions {
    double fallback_sigma;
    Vec imu_to_antenna;  // from IMU origin to GNSS antenna, expressed in IMU
};

// Poses keep the local map axes. ENU fixes constrain horizontal translation.
std::size_t constrain_gps(std::vector<Registration>& trajectory,
                         const std::vector<Capture>& captures,
                         const std::vector<Fix>& fixes, const GpsOptions& options);

struct LabeledPoint {
    Eigen::Vector3f point;
    std::uint8_t label;
};

class VoxelMap {
public:
    explicit VoxelMap(double size);
    ~VoxelMap();
    void add(const LabeledPoint& point);
    std::vector<LabeledPoint> finish() const;
private:
    struct State;
    std::unique_ptr<State> state_;
};
}
