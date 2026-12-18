#include "terrain.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

#ifdef TERRAIN_WITH_TORCH
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif
#include <ATen/Parallel.h>
#include <c10/core/InferenceMode.h>
#include <torch/cuda.h>
#include <torch/script.h>
#endif

namespace terrain {
#ifdef TERRAIN_WITH_TORCH
namespace {
std::vector<SemanticClass> parse_classes(const std::string& value) {
    std::istringstream input(value);
    std::vector<SemanticClass> result;
    for (std::string line; std::getline(input, line);) {
        std::istringstream row(line);
        int r, g, b;
        std::string name;
        if (!(row >> r >> g >> b) || row.get() != '\t' || !std::getline(row, name)
            || name.empty() || name.find_first_of("\t\r") != std::string::npos
            || r < 0 || r > 255 || g < 0 || g > 255 || b < 0 || b > 255) {
            throw std::runtime_error("Paleta semantica invalida en TorchScript");
        }
        result.push_back({std::move(name), {static_cast<std::uint8_t>(r),
            static_cast<std::uint8_t>(g), static_cast<std::uint8_t>(b)}});
    }
    if (result.size() < 2 || result.size() > unknown)
        throw std::runtime_error("Numero de clases semanticas invalido");
    return result;
}

class TorchSegmenter final : public Segmenter {
public:
    TorchSegmenter(const fs::path& path, const std::string& device) : device_(device) {
#ifdef _WIN32
        if (device == "cuda" && !LoadLibraryW(L"torch_cuda.dll"))
            throw std::runtime_error("No se pudo cargar torch_cuda.dll; revisa PATH");
#endif
        if (device_.is_cuda() && !torch::cuda::is_available())
            throw std::runtime_error("LibTorch no detecta una GPU CUDA");
        at::set_num_threads(4);
        std::ifstream stream(path, std::ios::binary);
        if (!stream) throw std::runtime_error("No se puede abrir el modelo: " + path.string());
        torch::jit::ExtraFilesMap meta{{"checkpoint_sha256", ""}, {"classes.tsv", ""},
                                     {"contract", ""}, {"trace_device", ""}};
        module_ = torch::jit::load(stream, device_, meta);
        if (meta.at("contract") != "terrain-semantic-rgb-v1" || meta.at("trace_device") != device)
            throw std::runtime_error("Modelo semantico incompatible; exporta para el dispositivo solicitado");
        id_ = meta.at("checkpoint_sha256");
        if (id_.size() != 64 || id_.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::runtime_error("Falta SHA-256 del checkpoint en el modelo semantico");
        classes_ = parse_classes(meta.at("classes.tsv"));
        module_.eval();
    }

    std::vector<std::uint8_t> predict(const Image& image) override {
        const c10::InferenceMode guard;
        // LibTorch from_blob borrows data. The exported graph never mutates the image.
        auto rgb = torch::from_blob(const_cast<std::uint8_t*>(image.rgb.data()),
                                    {image.height, image.width, 3}, torch::kUInt8).to(device_);
        auto result = module_.forward({rgb}).toTensor();
        if (result.sizes() != torch::IntArrayRef({image.height, image.width}) ||
            result.scalar_type() != torch::kUInt8)
            throw std::runtime_error("Se esperaba una mascara uint8 con las dimensiones RGB");
        result = result.to(torch::kCPU).contiguous();
        const auto* data = result.data_ptr<std::uint8_t>();
        return {data, data + result.numel()};
    }

    std::string model_id() const override { return id_; }
    const std::vector<SemanticClass>& classes() const override { return classes_; }

private:
    torch::Device device_;
    torch::jit::Module module_;
    std::string id_;
    std::vector<SemanticClass> classes_;
};
}
#endif

std::unique_ptr<Segmenter> load_segmenter(const fs::path& path, const std::string& device) {
#ifdef TERRAIN_WITH_TORCH
    return std::make_unique<TorchSegmenter>(path, device);
#else
    (void)path;
    (void)device;
    throw std::runtime_error("El ejecutable se compilo sin TERRAIN_WITH_TORCH");
#endif
}
}
