#include "terrain.hpp"

#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <deque>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace terrain {
namespace {
constexpr Stamp max_imu_gap = 100000000;
constexpr double correspondence_radius = .75;

struct Key {
    int x, y, z;
    bool operator==(const Key& other) const { return x == other.x && y == other.y && z == other.z; }
};

struct Hash {
    std::size_t operator()(const Key& k) const {
        return (std::size_t(static_cast<unsigned>(k.x)) * 73856093u)
            ^ (std::size_t(static_cast<unsigned>(k.y)) * 19349663u)
            ^ (std::size_t(static_cast<unsigned>(k.z)) * 83492791u);
    }
};

Key cell(const Vec& p, double size) {
    const auto k = (p / size).array().floor().cast<int>().eval();
    return {k.x(), k.y(), k.z()};
}

std::vector<Vec> sample(const Cloud& cloud, const Pose& imu_from_lidar) {
    constexpr std::size_t budget = 3500;
    std::unordered_set<Key, Hash> unique;
    std::vector<Vec> result;
    result.reserve(budget);
    for (const auto& point : cloud) {
        const double range_sq = point.cast<double>().squaredNorm();
        if (range_sq < 1.0 || range_sq > 55.0 * 55.0) continue;
        const Vec p = imu_from_lidar * point.cast<double>();
        if (unique.insert(cell(p, .32)).second) result.push_back(p);
    }
    if (result.size() <= budget) return result;
    std::vector<Vec> limited;
    limited.reserve(budget);
    for (std::size_t i = 0; i < budget; ++i) limited.push_back(result[i * result.size() / budget]);
    return limited;
}

class Index {
public:
    explicit Index(const std::deque<std::vector<Vec>>& history) {
        std::unordered_set<Key, Hash> unique;
        for (auto it = history.rbegin(); it != history.rend(); ++it) {
            for (const auto& p : *it) {
                if (unique.insert(cell(p, .24)).second) groups_[cell(p, correspondence_radius)].push_back(p);
            }
        }
    }

    const Vec* nearest(const Vec& p) const {
        const Key k = cell(p, correspondence_radius);
        const Vec* best = nullptr;
        double best_distance = correspondence_radius * correspondence_radius;
        for (int x = k.x - 1; x <= k.x + 1; ++x)
            for (int y = k.y - 1; y <= k.y + 1; ++y)
                for (int z = k.z - 1; z <= k.z + 1; ++z) {
                    const auto entry = groups_.find({x, y, z});
                    if (entry == groups_.end()) continue;
                    for (const auto& q : entry->second) {
                        const double distance = (q - p).squaredNorm();
                        if (distance < best_distance) {
                            best_distance = distance;
                            best = &q;
                        }
                    }
                }
        return best;
    }

private:
    std::unordered_map<Key, std::vector<Vec>, Hash> groups_;
};

struct Alignment {
    Pose delta = Pose::Identity();
    double rmse = std::numeric_limits<double>::infinity();
    double overlap = 0;
    std::size_t matches = 0;
};

Alignment align(const Index& target, const std::vector<Vec>& cloud, const Pose& pose) {
    Vec p_sum = Vec::Zero(), q_sum = Vec::Zero();
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    double weight_sum = 0, errors = 0;
    Alignment a;
    for (const auto& raw : cloud) {
        const Vec p = pose * raw;
        const Vec* q = target.nearest(p);
        if (!q) continue;
        ++a.matches;
        const double sq = (*q - p).squaredNorm();
        const double weight = sq > .25 * .25 ? .25 / std::sqrt(sq) : 1.;
        p_sum += weight * p;
        q_sum += weight * *q;
        covariance.noalias() += weight * p * q->transpose();
        weight_sum += weight;
        errors += sq;
    }
    a.overlap = static_cast<double>(a.matches) / cloud.size();
    if (a.matches < 25) return a;
    a.rmse = std::sqrt(errors / a.matches);
    covariance.noalias() -= (p_sum * q_sum.transpose()) / weight_sum;
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const auto& u = svd.matrixU();
    const auto& v = svd.matrixV();
    Eigen::Matrix3d sign = Eigen::Matrix3d::Identity();
    sign(2, 2) = (v * u.transpose()).determinant() < 0 ? -1 : 1;
    a.delta.linear() = v * sign * u.transpose();
    a.delta.translation() = (q_sum - a.delta.linear() * p_sum) / weight_sum;
    return a;
}

struct Motion {
    Eigen::Quaterniond rotation = Eigen::Quaterniond::Identity();
    Vec acceleration = Vec::Zero();
};

Motion integrate(const std::vector<Imu>& data, Stamp from, Stamp to) {
    const auto upper = std::upper_bound(data.begin(), data.end(), from,
                                        [](Stamp t, const Imu& s) { return t < s.time; });
    if (upper == data.begin() || data.back().time < to)
        throw std::runtime_error("La IMU no cubre el intervalo LiDAR");
    auto sample = std::prev(upper);
    if (sample->acceleration.norm() < 1e-6 && from == to)
        throw std::runtime_error("Aceleracion inicial IMU nula");
    Motion motion;
    if (from == to) {
        motion.acceleration = sample->acceleration;
        return motion;
    }
    for (Stamp t = from; t < to;) {
        const auto next = std::next(sample);
        if (next == data.end() || next->time - sample->time > max_imu_gap)
            throw std::runtime_error("Hueco IMU superior a 100 ms");
        const Stamp end = std::min(to, next->time);
        const double seconds = (end - t) * 1e-9;
        const double alpha = (0.5 * ((t - sample->time) + (end - sample->time))) / (next->time - sample->time);
        const Vec rate = sample->angular + alpha * (next->angular - sample->angular);
        const double speed = rate.norm();
        if (speed > 1e-9)
            motion.rotation = motion.rotation * Eigen::AngleAxisd(speed * seconds, rate / speed);
        motion.acceleration += seconds * (sample->acceleration + alpha * (next->acceleration - sample->acceleration));
        t = end;
        sample = next;
    }
    motion.acceleration /= (to - from) * 1e-9;
    return motion;
}
}

struct Slam::State {
    std::optional<Stamp> time;
    Pose pose = Pose::Identity();
    Vec velocity = Vec::Zero();
    std::deque<std::vector<Vec>> local_map;
};

Slam::Slam() : state_(std::make_unique<State>()) {}
Slam::~Slam() = default;

Registration Slam::add(const Cloud& cloud, const Calibration& calibration, Stamp time,
                       const std::vector<Imu>& imu) {
    auto& s = *state_;
    if (imu.empty() || (s.time && time <= *s.time))
        throw std::runtime_error("SLAM requiere IMU y capturas en orden estricto");
    const auto points = sample(cloud, calibration.imu_from_lidar);
    if (points.size() < 25) throw std::runtime_error("Puntos insuficientes para SLAM");
    const auto motion = integrate(imu, s.time.value_or(time), time);
    Registration result;
    if (!s.time) {
        const Vec up = motion.acceleration.normalized();
        const Vec forward = std::abs(up.x()) < .95 ? Vec::UnitX() : Vec::UnitY();
        const Vec x = (forward - forward.dot(up) * up).normalized();
        s.pose.linear().row(0) = x.transpose();
        s.pose.linear().row(1) = up.cross(x).transpose();
        s.pose.linear().row(2) = up.transpose();
        result.accepted = true;
        result.overlap = 1.;
    } else {
        const double dt = (time - *s.time) * 1e-9;
        Pose predicted = s.pose;
        predicted.translation() += s.velocity * std::min(dt, .35);
        predicted.linear() *= motion.rotation.normalized().toRotationMatrix();
        if (std::abs(motion.acceleration.norm() - 9.81) < 0.7) {
            const Vec observed_up = predicted.linear() * motion.acceleration.normalized();
            const auto leveling = Eigen::Quaterniond::FromTwoVectors(observed_up, Vec::UnitZ());
            predicted.linear() = Eigen::Quaterniond::Identity().slerp(.03, leveling).toRotationMatrix() * predicted.linear();
        }

        Pose estimate = predicted;
        const Index target(s.local_map);
        for (int iteration = 0; iteration < 9; ++iteration) {
            const auto alignment = align(target, points, estimate);
            if (alignment.matches < 25) break;
            const Vec step = alignment.delta * estimate.translation() - estimate.translation();
            const double angle = Eigen::AngleAxisd(alignment.delta.linear()).angle();
            if (step.norm() > 0.6 || angle > .22) break;
            estimate = alignment.delta * estimate;
            if (step.norm() < .006 && angle < .002) break;
        }
        const auto alignment = align(target, points, estimate);
        result.rmse = alignment.rmse;
        result.overlap = alignment.overlap;
        result.accepted = alignment.matches >= 25 && result.overlap >= .27 && result.rmse <= .45
            && (estimate.translation() - predicted.translation()).norm() <= .85
            && Eigen::AngleAxisd(estimate.linear() * predicted.linear().transpose()).angle() < .35;
        if (result.accepted) {
            s.velocity = .65 * s.velocity + .35 * (estimate.translation() - s.pose.translation()) / dt;
            if (s.velocity.norm() > 12) s.velocity = 12 * s.velocity.normalized();
            s.pose = estimate;
        } else {
            s.pose = predicted;
            s.velocity *= .5;
        }
    }
    s.time = time;
    if (result.accepted) {
        auto& next = s.local_map.emplace_back();
        next.reserve(points.size());
        for (const auto& p : points) next.push_back(s.pose * p);
        if (s.local_map.size() > 5) s.local_map.pop_front();
    }
    result.map_from_imu = s.pose;
    return result;
}

std::size_t constrain_gps(std::vector<Registration>& trajectory, const std::vector<Capture>& captures,
                          const std::vector<Fix>& fixes, const GpsOptions& options) {
    using Vec2 = Eigen::Vector2d;
    struct Observation {
        std::size_t index;
        Vec2 enu, local, lever;
        double sigma;
    };
    if (trajectory.size() != captures.size()) throw std::runtime_error("Trayectoria GPS incoherente");
    if (trajectory.size() < 3 || fixes.empty()) return 0;
    std::vector<Observation> observations;
    Stamp last_fix = -1;
    for (std::size_t i = 0; i < trajectory.size(); ++i) {
        if (!trajectory[i].accepted) continue;
        const auto t = captures[i].lidar_time;
        auto fix = std::lower_bound(fixes.begin(), fixes.end(), t,
                                    [](const Fix& f, Stamp s) { return f.time < s; });
        if (fix == fixes.end() || (fix != fixes.begin() && t - std::prev(fix)->time < fix->time - t)) --fix;
        if (std::abs(fix->time - t) > 100000000 || fix->time == last_fix) continue;
        const double sigma = fix->sigma_horizontal > 0 ? fix->sigma_horizontal : options.fallback_sigma;
        if (sigma <= 0 || !std::isfinite(sigma)) continue;
        const auto& pose = trajectory[i].map_from_imu;
        const Vec2 lever = (pose.linear() * options.imu_to_antenna).head<2>();
        observations.push_back({i, fix->enu.head<2>(), pose.translation().head<2>() + lever, lever,
                                std::max(.03, sigma)});
        last_fix = fix->time;
    }
    if (observations.size() < 3) return 0;

    // Estimate the ENU-to-map yaw from horizontal motion, with Huber weights.
    Eigen::Matrix2d map_from_enu = Eigen::Matrix2d::Identity();
    Vec2 offset = Vec2::Zero();
    for (int iteration = 0; iteration < 5; ++iteration) {
        Vec2 local_mean = Vec2::Zero(), enu_mean = Vec2::Zero();
        Eigen::Matrix2d cross = Eigen::Matrix2d::Zero();
        double total = 0, spread_local = 0, spread_enu = 0;
        for (const auto& obs : observations) {
            const double residual = (map_from_enu * obs.enu + offset - obs.local).norm();
            const double weight = (iteration && residual > 2 * obs.sigma ? 2 * obs.sigma / residual : 1)
                                  / (obs.sigma * obs.sigma);
            local_mean += weight * obs.local;
            enu_mean += weight * obs.enu;
            cross.noalias() += weight * obs.enu * obs.local.transpose();
            spread_local += weight * obs.local.squaredNorm();
            spread_enu += weight * obs.enu.squaredNorm();
            total += weight;
        }
        local_mean /= total;
        enu_mean /= total;
        if (spread_local / total - local_mean.squaredNorm() < 1.0 ||
            spread_enu / total - enu_mean.squaredNorm() < 1.0) return 0;
        cross.noalias() -= total * enu_mean * local_mean.transpose();
        const double x = cross.trace(), y = cross(0, 1) - cross(1, 0);
        if (std::hypot(x, y) < 1e-6) return 0;
        map_from_enu = Eigen::Rotation2Dd(std::atan2(y, x)).toRotationMatrix();
        offset = local_mean - map_from_enu * enu_mean;
    }

    // Optimize position corrections. Each odometry edge penalizes the change
    // of correction between adjacent poses, so local scan matching is preserved.
    const std::size_t count = trajectory.size();
    std::vector<double> diagonal(count, 0), off(count - 1, 0);
    std::vector<Vec2> rhs(count, Vec2::Zero());
    diagonal.front() = 1e6;  // anchor local origin
    for (std::size_t i = 1; i < count; ++i) {
        const double sigma = trajectory[i].accepted ? .10 : .5;
        const double weight = 1. / (sigma * sigma);
        diagonal[i - 1] += weight;
        diagonal[i] += weight;
        off[i - 1] = -weight;
    }
    std::size_t used = 0;
    for (const auto& obs : observations) {
        const Vec2 error = map_from_enu * obs.enu + offset - obs.local;
        if (error.norm() > std::max(.75, 4 * obs.sigma)) continue;
        const double weight = 1. / (obs.sigma * obs.sigma);
        diagonal[obs.index] += weight;
        rhs[obs.index] += weight * error;
        ++used;
    }
    if (used < 3) return 0;
    for (std::size_t i = 1; i < count; ++i) {
        const double multiplier = off[i - 1] / diagonal[i - 1];
        diagonal[i] -= multiplier * off[i - 1];
        rhs[i] -= multiplier * rhs[i - 1];
    }
    rhs.back() /= diagonal.back();
    for (std::size_t i = count - 1; i-- > 0;)
        rhs[i] = (rhs[i] - off[i] * rhs[i + 1]) / diagonal[i];
    for (std::size_t i = 0; i < count; ++i)
        trajectory[i].map_from_imu.translation().head<2>() += rhs[i] - rhs.front();
    return used;
}
}
