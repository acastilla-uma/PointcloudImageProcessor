#include "terrain.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

namespace {
using namespace terrain;
using Clock = std::chrono::steady_clock;
constexpr char trajectory_file[] = "trayectoria.csv";
constexpr char ply_file[] = "mapa.ply";
constexpr char report_file[] = "resumen.json";
constexpr char spool_file[] = "capturas.bin";
constexpr char classes_file[] = "clases.tsv";
constexpr char sample_file[] = "muestras_rgb_ids.bin";
using Palette = std::array<std::array<std::uint8_t, 3>, 256>;

struct Options {
    fs::path input, calibration, model, output;
    std::size_t frames = 0, start = 0, samples = 0;
    double max_skew = 50, voxel = 0;
    std::optional<GpsOptions> gps;
    std::string device = "cpu";
};

void usage() {
    std::cout << "terrain_replay --input DATA --calibration TXT --model SEMANTIC.ts --output DIR\n"
                 "  --frames N        Capturas a componer. 0 usa todas las disponibles.\n"
                 "  --start N         Indice 0-based del primer par valido (default 0).\n"
                 "  --max-skew-ms MS  Tolerancia imagen-LiDAR (default 50).\n"
                 "  --device cpu|cuda Inferencia nativa (default cpu).\n"
                 "  --voxel M         Tamano de voxel en metros. 0 desactiva.\n"
                 "  --samples N       Guarda N pares RGB y mascara repartidos por el replay.\n"
                 "  --use-gps --gps-lever-arm X Y Z\n"
                 "                    Fusion horizontal GPS, brazo IMU-antena en metros.\n"
                 "  --gps-sigma M     Incertidumbre horizontal cuando el CSV no la declara.\n";
}

double decimal(const std::string& s) {
    std::size_t end;
    const double value = std::stod(s, &end);
    if (end != s.size() || !std::isfinite(value)) throw std::runtime_error("Numero invalido: " + s);
    return value;
}

std::size_t integer(const std::string& s) {
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("Se esperaba un entero no negativo: " + s);
    const auto n = std::stoull(s);
    if (n > std::numeric_limits<std::size_t>::max()) throw std::runtime_error("Entero fuera de rango");
    return static_cast<std::size_t>(n);
}

Options parse(int argc, char** argv) {
    Options result;
    std::map<std::string, std::string> args;
    std::set<std::string> seen;
    std::optional<Vec> lever;
    for (int i = 1; i < argc; ++i) {
        const std::string key(argv[i]);
        if (!seen.insert(key).second) throw std::runtime_error("Opcion duplicada: " + key);
        if (key == "--use-gps") {
            result.gps = GpsOptions{0, Vec::Zero()};
        } else if (key == "--gps-lever-arm") {
            if (i + 3 >= argc) throw std::runtime_error("--gps-lever-arm requiere X Y Z");
            lever = Vec(decimal(argv[i + 1]), decimal(argv[i + 2]), decimal(argv[i + 3]));
            i += 3;
        } else {
            const std::set<std::string> allowed{"--input", "--calibration", "--model", "--output",
                "--frames", "--start", "--max-skew-ms", "--device", "--voxel", "--gps-sigma", "--samples"};
            if (!allowed.count(key) || i + 1 >= argc)
                throw std::runtime_error("Opcion desconocida o sin valor: " + key);
            args.emplace(key, argv[++i]);
        }
    }
    for (const char* key : {"--input", "--calibration", "--model", "--output"})
        if (!args.count(key) || args.at(key).empty()) throw std::runtime_error(std::string("Falta ") + key);
    result.input = args.at("--input");
    result.calibration = args.at("--calibration");
    result.model = args.at("--model");
    result.output = args.at("--output");
    if (args.count("--frames")) result.frames = integer(args.at("--frames"));
    if (args.count("--start")) result.start = integer(args.at("--start"));
    if (args.count("--samples")) result.samples = integer(args.at("--samples"));
    if (args.count("--max-skew-ms")) result.max_skew = decimal(args.at("--max-skew-ms"));
    if (args.count("--voxel")) result.voxel = decimal(args.at("--voxel"));
    if (args.count("--device")) result.device = args.at("--device");
    if (result.max_skew < 0 || result.voxel < 0 || (result.device != "cpu" && result.device != "cuda"))
        throw std::runtime_error("Parametro de voxel, dispositivo o tolerancia invalido");
    if (result.gps) {
        if (!lever) throw std::runtime_error("--use-gps requiere --gps-lever-arm X Y Z");
        result.gps->imu_to_antenna = *lever;
        if (args.count("--gps-sigma")) {
            result.gps->fallback_sigma = decimal(args.at("--gps-sigma"));
            if (result.gps->fallback_sigma <= 0) throw std::runtime_error("--gps-sigma debe ser positiva");
        }
    } else if (lever || args.count("--gps-sigma")) {
        throw std::runtime_error("Los parametros GPS requieren --use-gps");
    }
    return result;
}

bool contains(const fs::path& root, const fs::path& path) {
    const auto relative = path.lexically_relative(root);
    return !relative.empty() && *relative.begin() != "..";
}

class Stage {
public:
    explicit Stage(const fs::path& requested, const fs::path& input)
        : output_(fs::weakly_canonical(fs::absolute(requested))) {
        if (fs::exists(output_) || contains(fs::canonical(input), output_))
            throw std::runtime_error("La salida debe ser nueva y estar fuera de la secuencia");
        fs::create_directories(output_.parent_path());
        const auto suffix = Clock::now().time_since_epoch().count();
        for (int i = 0; i < 100; ++i) {
            path = output_.parent_path() / (".terrain-" + std::to_string(suffix) + "-" + std::to_string(i));
            if (fs::create_directory(path)) return;
        }
        throw std::runtime_error("No se pudo reservar un directorio temporal");
    }

    ~Stage() {
        if (complete_) return;
        std::error_code ec;
        for (auto name : {trajectory_file, ply_file, report_file, spool_file, classes_file, sample_file})
            fs::remove(path / name, ec);
        fs::remove(path, ec);
    }

    void publish() {
        fs::remove(path / spool_file);
        if (fs::exists(output_)) throw std::runtime_error("La salida ya existe");
        fs::rename(path, output_);
        complete_ = true;
    }

    fs::path path;
private:
    fs::path output_;
    bool complete_ = false;
};

struct Row {
    std::size_t points, classified;
    double load_ms, fuse_ms, slam_ms, prepare_ms, inference_ms, label_ms, spool_ms;
};

double milliseconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

void close_checked(std::ofstream& f) {
    f.close();
    if (!f) throw std::runtime_error("Error de escritura en la salida");
}

void write_sample(std::ostream& out, std::size_t index, const Capture& capture,
                  const Image& image, const std::vector<std::uint8_t>& mask) {
    // ASCII record header followed by interleaved RGB and one uint8 ID per pixel.
    out << index << ' ' << capture.image_time << ' ' << capture.lidar_time << ' '
        << image.width << ' ' << image.height << '\n';
    out.write(reinterpret_cast<const char*>(image.rgb.data()),
              static_cast<std::streamsize>(image.rgb.size()));
    out.write(reinterpret_cast<const char*>(mask.data()), static_cast<std::streamsize>(mask.size()));
    if (!out) throw std::runtime_error("Error al escribir la muestra de segmentacion");
}

// Same record layout in spool and binary PLY. Explicitly encode float32 little endian.
using Record = std::array<std::uint8_t, 16>;

Record record(const Eigen::Vector3f& xyz, std::uint8_t label, const Palette& palette) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    if (!xyz.allFinite()) throw std::runtime_error("Punto de salida fuera de rango");
    Record out{};
    for (int axis = 0; axis < 3; ++axis) {
        std::uint32_t bits;
        std::memcpy(&bits, xyz.data() + axis, sizeof(bits));
        for (int byte = 0; byte < 4; ++byte) out[4 * axis + byte] = static_cast<std::uint8_t>(bits >> (8 * byte));
    }
    out[12] = label;
    const auto& color = palette[label];
    std::copy(std::begin(color), std::end(color), out.begin() + 13);
    return out;
}

Vec position(const Record& r) {
    Vec xyz;
    for (int axis = 0; axis < 3; ++axis) {
        std::uint32_t bits = 0;
        for (int byte = 0; byte < 4; ++byte) bits |= std::uint32_t(r[4 * axis + byte]) << (8 * byte);
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        xyz[axis] = value;
    }
    return xyz;
}

void write_records(std::ostream& out, const std::vector<Record>& records) {
    static_assert(sizeof(Record) == 16);
    out.write(reinterpret_cast<const char*>(records.data()),
              static_cast<std::streamsize>(records.size() * sizeof(Record)));
    if (!out) throw std::runtime_error("Error al escribir puntos");
}

void ply_header(std::ostream& out, std::size_t num) {
    out << "ply\nformat binary_little_endian 1.0\n"
        << "comment semantic IDs in clases.tsv; 255=unknown\n"
        << "element vertex " << num << '\n'
        << "property float x\nproperty float y\nproperty float z\n"
        << "property uchar label\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
}

std::size_t write_map(const Stage& stage, const std::vector<Row>& stats,
                      const std::vector<Registration>& poses, const Calibration& cal,
                      std::size_t count, double voxel_size, const Palette& palette) {
    std::ifstream in(stage.path / spool_file, std::ios::binary);
    std::ofstream out(stage.path / ply_file, std::ios::binary);
    if (!in || !out) throw std::runtime_error("No se pudo abrir el mapa intermedio o final");
    std::unique_ptr<VoxelMap> voxels;
    if (voxel_size > 0) voxels = std::make_unique<VoxelMap>(voxel_size);
    else ply_header(out, count);
    std::vector<Record> records;
    for (std::size_t i = 0; i < poses.size(); ++i) {
        records.resize(stats[i].points);
        if (!in.read(reinterpret_cast<char*>(records.data()),
                     static_cast<std::streamsize>(records.size() * sizeof(Record))))
            throw std::runtime_error("Mapa intermedio truncado");
        const Pose map_from_lidar = poses[i].map_from_imu * cal.imu_from_lidar;
        for (auto& r : records) {
            const Eigen::Vector3f xyz = (map_from_lidar * position(r)).cast<float>();
            if (voxels) voxels->add({xyz, r[12]});
            else r = record(xyz, r[12], palette);
        }
        if (!voxels) write_records(out, records);
    }
    if (voxels) {
        const auto points = voxels->finish();
        count = points.size();
        ply_header(out, count);
        records.clear();
        for (const auto& p : points) {
            records.push_back(record(p.point, p.label, palette));
            if (records.size() == 65536) {
                write_records(out, records);
                records.clear();
            }
        }
        if (!records.empty()) write_records(out, records);
    }
    close_checked(out);
    return count;
}

void write_trajectory(const fs::path& path, const std::vector<Capture>& captures,
                      const std::vector<Registration>& poses, const Calibration& cal,
                      const std::vector<Row>& rows) {
    std::ofstream out(path);
    out << "lidar_ns,image_ns,skew_ms,tx,ty,tz,qx,qy,qz,qw,icp_accepted,icp_rmse_m,icp_overlap,"
           "points,classified,load_ms,fusion_ms,slam_ms,prepare_ms,inference_ms,label_ms,spool_ms\n"
        << std::setprecision(15);
    for (std::size_t i = 0; i < captures.size(); ++i) {
        const Pose pose = poses[i].map_from_imu * cal.imu_from_lidar;
        const Eigen::Quaterniond q(pose.linear());
        const auto& p = pose.translation();
        const auto& capture = captures[i];
        const auto& row = rows[i];
        out << capture.lidar_time << ',' << capture.image_time << ','
            << (capture.lidar_time - capture.image_time) / 1e6 << ','
            << p.x() << ',' << p.y() << ',' << p.z() << ','
            << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << ','
            << poses[i].accepted << ',';
        if (std::isfinite(poses[i].rmse)) out << poses[i].rmse;
        out << ',' << poses[i].overlap << ',' << row.points << ',' << row.classified
            << ',' << row.load_ms << ',' << row.fuse_ms << ',' << row.slam_ms << ',' << row.prepare_ms
            << ',' << row.inference_ms << ',' << row.label_ms << ',' << row.spool_ms << '\n';
    }
    close_checked(out);
}

void run(const Options& options) {
    const auto begin = Clock::now();
    auto replay = read_replay(options.input, options.max_skew);
    if (options.start >= replay.captures.size()) throw std::runtime_error("No hay capturas en el indice solicitado");
    const auto available = replay.captures.size() - options.start;
    const auto requested = options.frames ? options.frames : available;
    if (requested > available) throw std::runtime_error("Capturas solicitadas superan las disponibles: " + std::to_string(available));
    std::vector<Capture> captures(replay.captures.begin() + options.start,
                                  replay.captures.begin() + options.start + requested);
    const auto calibration = read_calibration(options.calibration);
    Stage stage(options.output, options.input);
    const auto model_begin = Clock::now();
    auto model = load_segmenter(options.model, options.device);
    const auto replay_begin = Clock::now();
    Palette palette{};
    palette[unknown] = {150, 150, 150};
    std::ofstream class_table(stage.path / classes_file);
    class_table << "id\tr\tg\tb\tnombre\n";
    const auto write_class = [&](std::size_t id, const std::string& name) {
        const auto& rgb = palette[id];
        class_table << id << '\t' << int(rgb[0]) << '\t' << int(rgb[1]) << '\t' << int(rgb[2])
                    << '\t' << name << '\n';
    };
    for (std::size_t i = 0; i < model->classes().size(); ++i) {
        palette[i] = model->classes()[i].rgb;
        write_class(i, model->classes()[i].name);
    }
    write_class(unknown, "Desconocido");
    close_checked(class_table);
    std::ofstream spool(stage.path / spool_file, std::ios::binary);
    if (!spool) throw std::runtime_error("No se pudo abrir el mapa intermedio");
    const auto sample_count = std::min(options.samples, captures.size());
    std::ofstream sample_stream;
    if (sample_count) {
        sample_stream.open(stage.path / sample_file, std::ios::binary);
        if (!sample_stream) throw std::runtime_error("No se pudo abrir la salida de muestras");
    }
    std::size_t saved_samples = 0;
    double sample_ms = 0;
    Slam slam;
    std::vector<Row> stats;
    std::vector<Registration> poses;
    std::vector<Record> records;
    std::size_t total = 0, classified = 0, rejected = 0;
    for (const auto& capture : captures) {
        const auto frame = stats.size();
        const bool save_sample = saved_samples < sample_count &&
            frame == (sample_count == 1 ? (requested - 1) / 2
                                      : saved_samples * (requested - 1) / (sample_count - 1));
        const auto t0 = Clock::now();
        const auto cloud = read_cloud(capture.lidar);
        const auto image = read_image(capture.image);
        const auto t1 = Clock::now();
        const auto fused = fuse(cloud, image, calibration, *model, save_sample);
        const auto t2 = Clock::now();
        poses.push_back(slam.add(cloud, calibration, capture.lidar_time, replay.imu));
        const auto t3 = Clock::now();
        records.clear();
        records.reserve(cloud.size());
        for (std::size_t j = 0; j < cloud.size(); ++j)
            records.push_back(record(cloud[j], fused.labels[j], palette));
        write_records(spool, records);
        total += cloud.size();
        classified += fused.classified;
        rejected += !poses.back().accepted;
        stats.push_back({cloud.size(), fused.classified,
                         milliseconds(t0, t1), milliseconds(t1, t2), milliseconds(t2, t3),
                         fused.prepare_ms, fused.inference_ms, fused.label_ms, milliseconds(t3, Clock::now())});
        if (save_sample) {
            const auto sample_begin = Clock::now();
            write_sample(sample_stream, options.start + frame, capture, image, fused.image_labels);
            ++saved_samples;
            sample_ms += milliseconds(sample_begin, Clock::now());
        }
        if (stats.size() == 1 || stats.size() % 20 == 0 || stats.size() == captures.size())
            std::cerr << "Capturas " << stats.size() << '/' << captures.size() << '\n';
    }
    if (sample_count) {
        const auto sample_begin = Clock::now();
        close_checked(sample_stream);
        sample_ms += milliseconds(sample_begin, Clock::now());
    }
    close_checked(spool);
    const auto replay_end = Clock::now();
    const std::size_t gps_used = options.gps ? constrain_gps(poses, captures, replay.fixes, *options.gps) : 0;
    if (options.gps && !gps_used)
        std::cerr << "GPS sin restricciones aplicables: revisa cobertura, covarianza y movimiento horizontal\n";
    const auto map_begin = Clock::now();
    const auto final_points = write_map(stage, stats, poses, calibration, total, options.voxel, palette);
    const auto map_end = Clock::now();
    write_trajectory(stage.path / trajectory_file, captures, poses, calibration, stats);
    std::ofstream report(stage.path / report_file);
    report << "{\n  \"capturas\": " << captures.size()
        << ",\n  \"pares_disponibles\": " << replay.captures.size()
        << ",\n  \"puntos_entrada\": " << total
        << ",\n  \"puntos_clasificados\": " << classified
        << ",\n  \"puntos_desconocidos\": " << total - classified
        << ",\n  \"clases_semanticas\": " << model->classes().size()
        << ",\n  \"muestras_segmentacion\": " << saved_samples
        << ",\n  \"muestras_ms\": " << sample_ms
        << ",\n  \"puntos_mapa\": " << final_points
        << ",\n  \"voxel_m\": " << options.voxel
        << ",\n  \"gps_solicitado\": " << (options.gps ? "true" : "false")
        << ",\n  \"restricciones_gps\": " << gps_used
        << ",\n  \"poses_sin_icp\": " << rejected
        << ",\n  \"checkpoint_sha256\": \"" << model->model_id() << "\""
        << ",\n  \"dispositivo\": \"" << options.device << "\""
        << ",\n  \"inicio\": " << options.start
        << ",\n  \"tolerancia_ms\": " << options.max_skew
        << ",\n  \"setup_ms\": " << milliseconds(begin, model_begin)
        << ",\n  \"model_load_ms\": " << milliseconds(model_begin, replay_begin)
        << ",\n  \"replay_ms\": " << milliseconds(replay_begin, replay_end)
        << ",\n  \"gps_ms\": " << milliseconds(replay_end, map_begin)
        << ",\n  \"map_export_ms\": " << milliseconds(map_begin, map_end)
        << ",\n  \"total_ms\": " << milliseconds(begin, Clock::now()) << "\n}\n";
    close_checked(report);
    stage.publish();
    std::cout << "Mapa terminado: " << final_points << " puntos en " << options.output.string() << '\n';
}
}

int main(int argc, char** argv) {
    try {
        if (argc == 1 || (argc == 2 && std::string(argv[1]) == "--help")) {
            usage();
            return 0;
        }
        run(parse(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "terrain_replay: " << error.what() << '\n';
        return 2;
    }
}
