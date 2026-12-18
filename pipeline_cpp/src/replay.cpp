#include "terrain.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <tuple>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#else
#include <png.h>
#endif

namespace terrain {
namespace {
std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> values(1);
    bool quoted = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const auto c = line[i];
        if (c == '"' && quoted && i + 1 < line.size() && line[i + 1] == '"') {
            values.back() += '"';
            ++i;
        } else if (c == '"') {
            quoted = !quoted;
        } else if (c == ',' && !quoted) {
            values.emplace_back();
        } else if (c != '\r') {
            values.back() += c;
        }
    }
    if (quoted) throw std::runtime_error("CSV con comillas sin cerrar");
    return values;
}

class Csv {
public:
    explicit Csv(const fs::path& path) : file_(path), path_(path) {
        std::string header;
        if (!std::getline(file_, header)) fail();
        if (header.compare(0, 3, "\xef\xbb\xbf") == 0) header.erase(0, 3);
        for (const auto& name : split_csv(header)) {
            if (!columns_.emplace(name, columns_.size()).second) fail();
        }
    }

    bool next() {
        std::string line;
        if (!std::getline(file_, line)) {
            if (!file_.eof()) fail();
            return false;
        }
        row_ = split_csv(line);
        if (row_.size() != columns_.size()) fail();
        return true;
    }

    const std::string& operator[](const std::string& name) const {
        const auto field = columns_.find(name);
        if (field == columns_.end()) throw std::runtime_error(path_.string() + ": falta " + name);
        return row_.at(field->second);
    }

private:
    [[noreturn]] void fail() const { throw std::runtime_error("CSV invalido: " + path_.string()); }
    std::ifstream file_;
    fs::path path_;
    std::map<std::string, std::size_t> columns_;
    std::vector<std::string> row_;
};

Stamp stamp(const std::string& s) {
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos) {
        throw std::runtime_error("Timestamp invalido: " + s);
    }
    return std::stoll(s);
}

double number(const std::string& s) {
    std::size_t end;
    const double x = std::stod(s, &end);
    if (end != s.size()) throw std::runtime_error("Numero invalido: " + s);
    return x;
}

Vec read_vec(const Csv& row, const std::string& name) {
    return {number(row[name + "_x"]), number(row[name + "_y"]), number(row[name + "_z"])};
}

fs::path source(const fs::path& root, const std::string& value) {
    const auto path = fs::canonical(root / fs::path(value));
    const auto relative = path.lexically_relative(root);
    if (relative.empty() || *relative.begin() == ".." || !fs::is_regular_file(path))
        throw std::runtime_error("Archivo fuera de la secuencia: " + value);
    return path;
}

Vec ecef(double lat, double lon, double altitude) {
    constexpr double a = 6378137.0;
    constexpr double e2 = 0.0066943799901413165;
    const double sin_lat = std::sin(lat);
    const double n = a / std::sqrt(1 - e2 * sin_lat * sin_lat);
    return {(n + altitude) * std::cos(lat) * std::cos(lon),
            (n + altitude) * std::cos(lat) * std::sin(lon), (n * (1 - e2) + altitude) * sin_lat};
}

std::vector<Fix> read_gps(const fs::path& path) {
    Csv csv(path);
    std::map<Stamp, std::tuple<double, double, double, double>> valid;
    constexpr double radians = 0.01745329251994329577;
    while (csv.next()) {
        if (number(csv["status"]) < 0) continue;
        const double lat = number(csv["latitud"]), lon = number(csv["longitud"]);
        const double alt = number(csv["altitud"]);
        if (!std::isfinite(lat) || !std::isfinite(lon) || !std::isfinite(alt)
            || std::abs(lat) > 90 || std::abs(lon) > 180) continue;
        double sigma = 0;
        const double east = number(csv["cov_posicion_0"]), north = number(csv["cov_posicion_4"]);
        if (number(csv["tipo_covarianza"]) > 0 && east > 0 && north > 0
            && std::isfinite(east) && std::isfinite(north)) {
            sigma = std::sqrt(std::max(east, north));
        }
        const auto time = stamp(csv["tiempo_ns"]);
        auto [entry, fresh] = valid.try_emplace(time, lat * radians, lon * radians, alt, sigma);
        if (!fresh && sigma > 0 && (std::get<3>(entry->second) == 0 || sigma < std::get<3>(entry->second)))
            entry->second = {lat * radians, lon * radians, alt, sigma};
    }
    if (valid.empty()) return {};
    const auto& first = valid.begin()->second;
    const double lat0 = std::get<0>(first), lon0 = std::get<1>(first), alt0 = std::get<2>(first);
    const Vec origin = ecef(lat0, lon0, alt0);
    const double slat = std::sin(lat0), clat = std::cos(lat0);
    const double slon = std::sin(lon0), clon = std::cos(lon0);
    Eigen::Matrix3d enu_from_ecef;
    enu_from_ecef << -slon, clon, 0,
                     -slat * clon, -slat * slon, clat,
                      clat * clon, clat * slon, slat;
    std::vector<Fix> fixes;
    fixes.reserve(valid.size());
    for (const auto& [time, values] : valid) {
        const auto [lat, lon, alt, sigma] = values;
        fixes.push_back({time, enu_from_ecef * (ecef(lat, lon, alt) - origin), sigma});
    }
    return fixes;
}

std::string field(const std::string& header, const char* key, const char* pattern) {
    const std::regex regex(std::string("['\"]") + key + "['\"]\\s*:\\s*" + pattern);
    std::smatch match;
    if (!std::regex_search(header, match, regex)) throw std::runtime_error(std::string("NPY sin ") + key);
    return match[1].str();
}

std::uint32_t little_unsigned(std::istream& in, int bytes) {
    std::uint32_t value = 0;
    for (int i = 0; i < bytes; ++i) {
        const int byte = in.get();
        if (byte < 0) throw std::runtime_error("Cabecera NPY truncada");
        value |= static_cast<std::uint32_t>(byte) << (i * 8);
    }
    return value;
}

float little_float(const char* p) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    std::uint32_t bits = 0;
    for (int i = 0; i < 4; ++i) bits |= std::uint32_t(static_cast<unsigned char>(p[i])) << (8 * i);
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}
}

Replay read_replay(const fs::path& root_path, double max_difference_ms) {
    Replay result;
    const auto root = fs::canonical(root_path);
    Csv pairs(root / "correspondencias.csv");
    std::map<Stamp, Capture> chosen;
    while (pairs.next()) {
        if (pairs["nube"].empty() || pairs["imagen"].empty()) continue;
        const Stamp lidar = stamp(pairs["tiempo_nube_ns"]), image = stamp(pairs["tiempo_imagen_ns"]);
        const auto difference = std::abs(lidar - image);
        if (difference / 1e6 > max_difference_ms) continue;
        Capture candidate{lidar, image, pairs["nube"], pairs["imagen"]};
        auto [entry, fresh] = chosen.try_emplace(lidar, candidate);
        if (!fresh) {
            auto& old = entry->second;
            if (old.lidar != candidate.lidar) throw std::runtime_error("Dos nubes con el mismo timestamp");
            if (std::tuple(difference, image, candidate.image)
                < std::tuple(std::abs(lidar - old.image_time), old.image_time, old.image)) {
                old = std::move(candidate);
            }
        }
    }
    for (auto& entry : chosen) {
        auto& capture = entry.second;
        capture.lidar = source(root, capture.lidar.string());
        capture.image = source(root, capture.image.string());
        result.captures.push_back(std::move(capture));
    }

    Csv imu(root / "imu.csv");
    while (imu.next()) {
        const auto t = stamp(imu["tiempo_ns"]);
        const auto a = read_vec(imu, "aceleracion_lineal");
        const auto w = read_vec(imu, "velocidad_angular");
        if (!a.allFinite() || !w.allFinite()) throw std::runtime_error("IMU con medidas no finitas");
        result.imu.push_back({t, a, w});
    }
    std::sort(result.imu.begin(), result.imu.end(), [](const Imu& a, const Imu& b) { return a.time < b.time; });
    if (std::adjacent_find(result.imu.begin(), result.imu.end(),
        [](const Imu& a, const Imu& b) { return a.time == b.time; }) != result.imu.end()) {
        throw std::runtime_error("IMU con timestamps duplicados");
    }
    result.fixes = read_gps(root / "gps.csv");
    return result;
}

Calibration read_calibration(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("No se puede abrir la calibracion: " + path.string());
    std::stringstream input;
    for (std::string line; std::getline(in, line);) input << line.substr(0, line.find('#')) << '\n';
    Calibration c{};
    const auto read_pose = [&]() {
        Pose pose;
        for (int row = 0; row < 4; ++row)
            for (int col = 0; col < 4; ++col) input >> pose.matrix()(row, col);
        if (!input || !pose.matrix().allFinite() ||
            !pose.matrix().row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1), 1e-8) ||
            !(pose.linear().transpose() * pose.linear()).isApprox(Eigen::Matrix3d::Identity(), 1e-6)
            || std::abs(pose.linear().determinant() - 1) > 1e-6)
            throw std::runtime_error("Transformacion extrinseca invalida: " + path.string());
        return pose;
    };
    input >> c.width >> c.height;
    for (double& value : c.intrinsics) input >> value;
    for (double& value : c.distortion) input >> value;
    for (double& value : c.normalized_limit) input >> value;
    c.lidar_from_camera = read_pose();
    c.imu_from_lidar = read_pose();
    const auto finite = [](double v) { return std::isfinite(v); };
    std::string extra;
    if ((input >> extra) || c.width <= 0 || c.height <= 0
        || !std::all_of(c.intrinsics.begin(), c.intrinsics.end(), finite)
        || !std::all_of(c.distortion.begin(), c.distortion.end(), finite)
        || !std::all_of(c.normalized_limit.begin(), c.normalized_limit.end(), finite)
        || c.normalized_limit[0] <= 0 || c.normalized_limit[1] <= 0
        || c.intrinsics[0] <= 0 || c.intrinsics[1] <= 0) {
        throw std::runtime_error("Calibracion intrinseca invalida: " + path.string());
    }
    return c;
}

Cloud read_cloud(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    char magic[6]{};
    in.read(magic, 6);
    if (std::memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error("NPY invalido: " + path.string());
    const int version = in.get();
    in.get(); // minor version
    if (version < 1 || version > 3) throw std::runtime_error("Version NPY incompatible");
    const auto size = little_unsigned(in, version == 1 ? 2 : 4);
    if (size > 1024 * 1024) throw std::runtime_error("Cabecera NPY demasiado grande");
    std::string header(size, '\0');
    if (!in.read(header.data(), size)) throw std::runtime_error("Cabecera NPY truncada");
    if (field(header, "fortran_order", "(False|True)") != "False")
        throw std::runtime_error("NPY con orden Fortran");
    std::string shape = field(header, "shape", "\\(([^)]*)\\)");
    std::replace(shape.begin(), shape.end(), ',', ' ');
    std::istringstream dimensions(shape);
    std::size_t count = 1, dim;
    while (dimensions >> dim) {
        if (!dim || dim > 10000000 / count) throw std::runtime_error("Dimension NPY fuera de rango");
        count *= dim;
    }
    if (!dimensions.eof()) throw std::runtime_error("Shape NPY invalido");
    std::string descr = field(header, "descr", "\\[([^\\]]*)\\]");
    const std::regex dtype(R"(\(\s*['"]([^'"]*)['"]\s*,\s*['"]([<|])([fuiV])([0-9]+)['"]\s*\))");
    std::array<std::optional<std::size_t>, 3> xyz;
    std::size_t stride = 0, previous = 0;
    for (std::sregex_iterator it(descr.begin(), descr.end(), dtype), end; it != end; ++it) {
        const auto& item = *it;
        if (descr.substr(previous, static_cast<std::size_t>(item.position()) - previous)
                .find_first_not_of(" ,\t") != std::string::npos)
            throw std::runtime_error("Dtype NPY incompatible");
        previous = static_cast<std::size_t>(item.position() + item.length());
        const auto name = item[1].str();
        const auto bytes = std::stoul(item[4].str());
        if (!bytes || bytes > 1024 || stride > 4096 - bytes) throw std::runtime_error("Dtype NPY invalido");
        if (name.size() == 1 && name[0] >= 'x' && name[0] <= 'z') {
            auto& axis = xyz[name[0] - 'x'];
            if (axis || item[2] != "<" || item[3] != "f" || bytes != 4) {
                throw std::runtime_error("XYZ NPY debe ser float32 little endian");
            }
            axis = stride;
        }
        stride += bytes;
    }
    if (!xyz[0] || !xyz[1] || !xyz[2] ||
        descr.substr(previous).find_first_not_of(" ,\t") != std::string::npos) {
        throw std::runtime_error("Campos XYZ NPY ausentes o incompatibles");
    }
    const auto payload = static_cast<std::uintmax_t>(stride) * count;
    if (payload > 512 * 1024 * 1024 || fs::file_size(path) != static_cast<std::uintmax_t>(in.tellg()) + payload)
        throw std::runtime_error("Tamano NPY incompatible con shape y dtype");
    std::vector<char> raw(static_cast<std::size_t>(payload));
    if (!in.read(raw.data(), static_cast<std::streamsize>(raw.size()))) throw std::runtime_error("NPY truncado");
    Cloud points;
    points.reserve(count);
    for (std::size_t offset = 0; offset < raw.size(); offset += stride) {
        const auto* p = raw.data() + offset;
        Eigen::Vector3f xyz_point(little_float(p + *xyz[0]), little_float(p + *xyz[1]), little_float(p + *xyz[2]));
        if (xyz_point.allFinite() && xyz_point.cwiseAbs().maxCoeff() > 0) points.push_back(xyz_point);
    }
    if (points.empty()) throw std::runtime_error("Nube sin XYZ validos: " + path.string());
    return points;
}

Image read_image(const fs::path& path) {
#ifdef _WIN32
    struct Com {
        HRESULT status = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        ~Com() { if (SUCCEEDED(status)) CoUninitialize(); }
    } com;
    const auto check = [&](HRESULT hr) {
        if (FAILED(hr)) throw std::runtime_error("No se puede leer la imagen: " + path.string());
    };
    if (com.status != RPC_E_CHANGED_MODE) check(com.status);
    using Microsoft::WRL::ComPtr;
    ComPtr<IWICImagingFactory> factory;
    check(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                           IID_PPV_ARGS(factory.GetAddressOf())));
    ComPtr<IWICBitmapDecoder> decoder;
    check(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ,
                                             WICDecodeMetadataCacheOnDemand, &decoder));
    ComPtr<IWICBitmapFrameDecode> frame;
    check(decoder->GetFrame(0, &frame));
    ComPtr<IWICFormatConverter> converter;
    check(factory->CreateFormatConverter(&converter));
    check(converter->Initialize(frame.Get(), GUID_WICPixelFormat24bppRGB,
          WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom));
    UINT w, h;
    check(converter->GetSize(&w, &h));
    if (!w || !h || w > 8192 || h > 8192) throw std::runtime_error("Tamano de imagen fuera de rango");
    Image image{static_cast<int>(w), static_cast<int>(h), std::vector<std::uint8_t>(w * h * 3)};
    check(converter->CopyPixels(nullptr, w * 3, static_cast<UINT>(image.rgb.size()), image.rgb.data()));
    return image;
#else
    png_image png{};
    png.version = PNG_IMAGE_VERSION;
    struct Release { png_image& png; ~Release() { png_image_free(&png); } } release{png};
    if (!png_image_begin_read_from_file(&png, path.c_str()))
        throw std::runtime_error(path.string() + ": " + png.message);
    if (!png.width || !png.height || png.width > 8192 || png.height > 8192)
        throw std::runtime_error("Tamano de imagen fuera de rango");
    png.format = PNG_FORMAT_RGB;
    Image image{static_cast<int>(png.width), static_cast<int>(png.height),
                std::vector<std::uint8_t>(PNG_IMAGE_SIZE(png))};
    if (!png_image_finish_read(&png, nullptr, image.rgb.data(), 0, nullptr))
        throw std::runtime_error(path.string() + ": " + png.message);
    return image;
#endif
}
}
