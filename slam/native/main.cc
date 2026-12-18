// Offline adapter for the RELLIS-3D Cartographer baseline. No ROS dependency.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cartographer/common/configuration_file_resolver.h"
#include "cartographer/common/lua_parameter_dictionary.h"
#include "cartographer/common/time.h"
#include "cartographer/mapping/map_builder.h"
#include "cartographer/mapping/trajectory_builder_interface.h"
#include "cartographer/sensor/fixed_frame_pose_data.h"
#include "cartographer/sensor/imu_data.h"
#include "cartographer/sensor/timed_point_cloud_data.h"
#include "glog/logging.h"

namespace fs = std::filesystem;
namespace cg = cartographer;
using SensorId = cg::mapping::TrajectoryBuilderInterface::SensorId;

std::vector<std::string> SplitCsv(std::string line) {
  if (!line.empty() && line.back() == '\r') line.pop_back();
  std::vector<std::string> values;
  std::string value;
  bool quoted = false;
  for (size_t i = 0; i < line.size(); ++i) {
    if (line[i] == '"') {
      if (quoted && i + 1 < line.size() && line[i + 1] == '"') {
        value += '"'; ++i;
      } else quoted = !quoted;
    } else if (line[i] == ',' && !quoted) {
      values.push_back(value); value.clear();
    } else value += line[i];
  }
  if (quoted) throw std::runtime_error("Unterminated CSV quote");
  values.push_back(value);
  return values;
}

class Csv {
 public:
  Csv(const fs::path& path, const std::vector<std::string>& header) : file_(path) {
    std::string line;
    if (!file_ || !std::getline(file_, line) || SplitCsv(line) != header)
      throw std::runtime_error("Missing file or unexpected CSV header: " + path.string());
    columns_ = header.size();
  }
  bool Next(std::vector<std::string>* row) {
    std::string line;
    if (!std::getline(file_, line)) {
      if (!file_.eof()) throw std::runtime_error("CSV read failed");
      return false;
    }
    *row = SplitCsv(line);
    if (row->size() != columns_) throw std::runtime_error("CSV column count mismatch");
    return true;
  }
 private:
  std::ifstream file_;
  size_t columns_;
};

int64_t Integer(const std::string& value) {
  size_t consumed;
  const auto result = std::stoll(value, &consumed);
  if (consumed != value.size() || result < 0)
    throw std::runtime_error("Invalid non-negative timestamp");
  return result;
}
double Number(const std::string& value) {
  size_t consumed;
  const auto result = std::stod(value, &consumed);
  if (consumed != value.size() || !std::isfinite(result))
    throw std::runtime_error("Invalid finite numeric value");
  return result;
}
cg::common::Time Time(const int64_t ns) {
  return cg::common::FromUniversal(ns / 100 +
      cg::common::kUtsEpochOffsetFromUnixEpochInSeconds * 10000000ll);
}

struct Event {
  int64_t ns;
  int kind;  // IMU before GPS before range at equal timestamps.
  std::vector<std::string> values;
};

cg::sensor::TimedPointCloudData Cloud(const fs::path& root,
                                    const Event& event,
                                    const Eigen::Vector3f& origin) {
  const fs::path relative(event.values.at(1));
  if (relative.is_absolute()) throw std::runtime_error("Cloud path must be relative");
  const auto base = fs::canonical(root);
  const auto path = fs::canonical(root / relative);
  const auto rel = path.lexically_relative(base);
  if (rel.empty() || *rel.begin() == "..") throw std::runtime_error("Cloud outside input directory");
  const auto bytes = fs::file_size(path);
  if (bytes == 0 || bytes % (3 * sizeof(float)) != 0)
    throw std::runtime_error("Invalid float32 XYZ cloud size: " + path.string());
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("Cannot open cloud");
  cg::sensor::TimedPointCloud ranges;
  ranges.reserve(bytes / (3 * sizeof(float)));
  float xyz[3];
  while (file.read(reinterpret_cast<char*>(xyz), sizeof(xyz))) {
    if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2]))
      throw std::runtime_error("Non-finite point");
    // The published RELLIS baseline uses the header time for every point.
    ranges.emplace_back(xyz[0], xyz[1], xyz[2], 0.f);
  }
  if (!file.eof()) throw std::runtime_error("Cloud read failure");
  return {Time(event.ns), origin, std::move(ranges)};
}

int main(int argc, char** argv) {
  google::InitGoogleLogging(argv[0]);
  FLAGS_logtostderr = true;
  try {
    std::map<std::string, std::string> args;
    bool use_gps = false;
    for (int i = 1; i < argc; ++i) {
      std::string key(argv[i]);
      if (key == "--use-gps") { use_gps = true; continue; }
      if (i + 1 == argc || key.rfind("--", 0) != 0)
        throw std::runtime_error("Arguments must be --key value or --use-gps");
      if (!args.emplace(key, argv[++i]).second) throw std::runtime_error("Duplicate argument");
    }
    const std::set<std::string> allowed = {"--input", "--output", "--configuration-directory",
      "--configuration-basename", "--origin-x", "--origin-y", "--origin-z", "--gps-sigma-m"};
    for (const auto& item : args)
      if (!allowed.count(item.first)) throw std::runtime_error("Unknown argument: " + item.first);
    const fs::path input(args.at("--input"));
    const fs::path output(args.at("--output"));
    if (fs::exists(output)) throw std::runtime_error("Output already exists");
    const auto configuration_directory = args.at("--configuration-directory");
    const auto basename = args.at("--configuration-basename");
    auto resolver = std::make_unique<cg::common::ConfigurationFileResolver>(
        std::vector<std::string>{configuration_directory});
    const auto code = resolver->GetFileContentOrDie(basename);
    auto dictionary = cg::common::LuaParameterDictionary::NonReferenceCounted(code, std::move(resolver));
    auto map_options = cg::mapping::CreateMapBuilderOptions(dictionary->GetDictionary("map_builder").get());
    auto trajectory_options = cg::mapping::CreateTrajectoryBuilderOptions(dictionary->GetDictionary("trajectory_builder").get());
    // GPS is translation-only: a NavSatFix does not measure orientation.
    if (use_gps) {
      const double sigma = Number(args.at("--gps-sigma-m"));
      if (sigma <= 0.) throw std::runtime_error("GPS sigma must be positive");
      auto* optimization = map_options.mutable_pose_graph_options()->mutable_optimization_problem_options();
      optimization->set_fixed_frame_pose_rotation_weight(0.);
      // These weights multiply residuals before Ceres squares them.
      optimization->set_fixed_frame_pose_translation_weight(1. / sigma);
    } else if (args.count("--gps-sigma-m")) {
      throw std::runtime_error("--gps-sigma-m requires --use-gps");
    }

    std::vector<Event> events;
    const auto append = [&](const char* name, int kind, std::vector<std::string> header) {
      Csv csv(input / name, header);
      std::vector<std::string> row;
      int64_t last_ticks = -1;
      size_t count = 0;
      while (csv.Next(&row)) {
        const auto ns = Integer(row.at(0));
        if (ns / 100 <= last_ticks) throw std::runtime_error(std::string(name) + ": timestamps must strictly increase at 100ns resolution");
        last_ticks = ns / 100;
        events.push_back({ns, kind, row}); ++count;
      }
      if (!count) throw std::runtime_error(std::string(name) + ": empty sensor stream");
    };
    append("imu.csv", 0, {"tiempo_ns", "ax", "ay", "az", "gx", "gy", "gz"});
    if (use_gps) append("gps.csv", 1, {"tiempo_ns", "x", "y", "z"});
    append("scans.csv", 2, {"tiempo_ns", "path"});
    std::sort(events.begin(), events.end(), [](const Event& a, const Event& b) {
      return a.ns < b.ns || (a.ns == b.ns && a.kind < b.kind);
    });
    std::map<int64_t, int64_t> original_ns;
    std::set<SensorId> sensors = {{SensorId::SensorType::RANGE, "range"}, {SensorId::SensorType::IMU, "imu"}};
    if (use_gps) sensors.insert({SensorId::SensorType::FIXED_FRAME_POSE, "gps"});
    cg::mapping::MapBuilder builder(map_options);
    const int trajectory = builder.AddTrajectoryBuilder(sensors, trajectory_options, nullptr);
    auto* sink = builder.GetTrajectoryBuilder(trajectory);
    Eigen::Vector3f origin = Eigen::Vector3f::Zero();
    const char* axes[] = {"--origin-x", "--origin-y", "--origin-z"};
    for (int i = 0; i < 3; ++i) if (args.count(axes[i])) origin[i] = Number(args.at(axes[i]));
    for (const auto& event : events) {
      const auto& v = event.values;
      if (event.kind == 0) {
        sink->AddSensorData("imu", cg::sensor::ImuData{Time(event.ns),
          Eigen::Vector3d(Number(v[1]), Number(v[2]), Number(v[3])),
          Eigen::Vector3d(Number(v[4]), Number(v[5]), Number(v[6]))});
      } else if (event.kind == 1) {
        sink->AddSensorData("gps", cg::sensor::FixedFramePoseData{Time(event.ns),
          cg::common::optional<cg::transform::Rigid3d>(cg::transform::Rigid3d(
            Eigen::Vector3d(Number(v[1]), Number(v[2]), Number(v[3])), Eigen::Quaterniond::Identity()))});
      } else {
        original_ns.emplace(cg::common::ToUniversal(Time(event.ns)), event.ns);
        sink->AddSensorData("range", Cloud(input, event, origin));
      }
    }
    builder.FinishTrajectory(trajectory);
    builder.pose_graph()->RunFinalOptimization();
    // Prepare the complete result before opening the output. Initial scans with
    // no IMU initialization have no node and are deliberately not fabricated.
    std::ostringstream result;
    result << "tiempo_ns,tx,ty,tz,qx,qy,qz,qw\n" << std::setprecision(17);
    size_t count = 0;
    for (const auto& node : builder.pose_graph()->GetTrajectoryNodes()) {
      if (node.id.trajectory_id != trajectory || !node.data.constant_data) continue;
      const auto raw = original_ns.find(cg::common::ToUniversal(node.data.time()));
      if (raw == original_ns.end()) throw std::runtime_error("Unexpected node timestamp");
      const auto& pose = node.data.global_pose;
      const auto& t = pose.translation(); const auto& q = pose.rotation();
      if (!t.allFinite() || !q.coeffs().allFinite()) throw std::runtime_error("Non-finite optimized pose");
      result << raw->second << ',' << t.x() << ',' << t.y() << ',' << t.z() << ','
             << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << '\n';
      ++count;
    }
    if (count == 0) throw std::runtime_error("SLAM produced no trajectory nodes");
    std::ofstream file(output, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open trajectory output");
    file << result.str(); file.close();
    if (!file) throw std::runtime_error("Cannot write trajectory output");
    std::cerr << "Exported " << count << " optimized nodes for " << original_ns.size() << " scans\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "spf_cartographer: " << error.what() << '\n'; return 2;
  }
}
