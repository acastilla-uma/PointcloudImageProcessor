"""Exporta el Mask2Former Swin-S publicado por Pascual-Hernández et al."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.parse import quote
from urllib.request import urlopen

import torch
from torch.nn import functional as F

REPOSITORY = "roboticslaburjc-org/cross-dataset-visual-offroad-segmentation"
WEIGHT = ("combo-reduced-strong_aug/mask2former_swin-s_8xb2-90k_cityscapes-512x1024"
          "-epoch=epoch=22-step=step=39261-val_miou=val_miou=0.79.pt")
URL = f"https://huggingface.co/{REPOSITORY}/resolve/main/{quote(WEIGHT)}"
SHA256 = "3ecadcce00c326ee23b8b6e49852df8932516ca087f2552b66d7bd39618be421"
PROJECT = Path(__file__).resolve().parents[1]


def verify(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"SHA-256 incorrecto para el checkpoint oficial: {path}")


def checkpoint(path, download):
    if path.is_file():
        verify(path)
    elif download:
        print(f"Descargando el checkpoint oficial en {path}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            partial = Path(directory) / "checkpoint.pt"
            with urlopen(URL, timeout=30) as response, partial.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
            verify(partial)
            partial.replace(path)
    else:
        raise FileNotFoundError(path)
    return path


def class_table(model, count, ontology):
    if ontology:
        raw = json.loads(ontology.read_text(encoding="utf-8-sig"))
        indexed = {item["idx"]: (name, item["rgb"]) for name, item in raw.items()}
        if len(indexed) != len(raw) or set(indexed) != set(range(count)):
            raise ValueError("La ontología debe cubrir exactamente los índices de salida del checkpoint")
    else:
        meta = getattr(model, "dataset_meta", None) or {}
        names = meta.get("classes") or ()
        colors = meta.get("palette") or ()
        if len(names) == count and len(colors) == count:
            indexed = dict(enumerate(zip(names, colors)))
        else:
            print("El checkpoint no contiene una ontología completa. Se exportan IDs; usa --ontology para nombrarlos.",
                  flush=True)
            indexed = {i: (f"Clase {i}", tuple(64 + (i * step + shift) % 192
                        for step, shift in ((73, 53), (131, 97), (181, 11)))) for i in range(count)}
    lines = []
    for i in range(count):
        name, rgb = indexed[i]
        if (not isinstance(name, str) or not name.strip() or any(c in name for c in "\r\n\t\0")
                or len(rgb) != 3 or any(not 0 <= int(value) <= 255 for value in rgb)):
            raise ValueError(f"Entrada de ontología inválida para ID {i}")
        lines.append(f"{int(rgb[0])} {int(rgb[1])} {int(rgb[2])}\t{name}")
    return "\n".join(lines) + "\n"


class SemanticMask(torch.nn.Module):
    def __init__(self, model, height, width):
        super().__init__()
        self.model = model
        self.height, self.width = height, width
        preprocessor = model.data_preprocessor
        self.register_buffer("mean", preprocessor.mean.detach().reshape(1, 3, 1, 1).clone())
        self.register_buffer("std", preprocessor.std.detach().reshape(1, 3, 1, 1).clone())
        self.metadata = [{"img_shape": (height, width), "ori_shape": (height, width),
                          "pad_shape": (height, width), "batch_input_shape": (height, width),
                          "padding_size": [0, 0, 0, 0]}]

    def forward(self, rgb):
        x = rgb.permute(2, 0, 1).unsqueeze(0).float()
        x = F.interpolate(x, (self.height, self.width), mode="bilinear", align_corners=False)
        scores = self.model.encode_decode((x - self.mean) / self.std, self.metadata)
        scores = F.interpolate(scores, (rgb.shape[0], rgb.shape[1]), mode="bilinear", align_corners=False)
        return scores.argmax(1)[0].to(torch.uint8)


def export(args):
    weight = checkpoint(args.checkpoint, args.download)
    try:
        from mmcv.ops.multi_scale_deform_attn import (
            MultiScaleDeformableAttnFunction,
            multi_scale_deformable_attn_pytorch,
        )
        import mmdet.models  # noqa: F401
        import mmseg.models  # noqa: F401
    except ImportError as error:
        raise RuntimeError("Instala el entorno OpenMMLab de exportación indicado en el README") from error

    # The authors serialize a complete Python model. Only deserialize the verified artifact.
    model = torch.load(weight, map_location="cpu", weights_only=False)
    if (not isinstance(model, torch.nn.Module) or not hasattr(model, "encode_decode")
            or type(model.backbone).__name__ != "SwinTransformer"
            or type(model.decode_head).__name__ != "Mask2FormerHead"):
        raise ValueError("El checkpoint no contiene el Mask2Former esperado")
    count = int(model.decode_head.num_classes)
    if not 2 <= count <= 255:
        raise ValueError("Número de clases fuera del intervalo representable")
    palette = class_table(model, count, args.ontology)

    # Trace the reference tensor implementation so the graph uses only ATen operators.
    def deformable(value, shapes, starts, locations, weights, im2col_step):
        return multi_scale_deformable_attn_pytorch(value, shapes, locations, weights)

    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    wrapped = SemanticMask(model.eval(), args.height, args.width).to(args.device).eval()
    rgb = torch.randint(256, (args.height, args.width, 3), dtype=torch.uint8, device=args.device)
    original = MultiScaleDeformableAttnFunction.apply
    with torch.no_grad():
        expected = wrapped(rgb)
        try:
            MultiScaleDeformableAttnFunction.apply = staticmethod(deformable)
            traced = torch.jit.trace(wrapped, rgb, check_trace=False)
            actual = traced(rgb)
            match = (expected == actual).float().mean().item()
            if match < .999:
                raise RuntimeError(f"La exportación sólo reproduce {match:.2%} de la máscara de referencia")
            # Verify that camera dimensions are dynamic even though network dimensions are fixed.
            other = torch.zeros((args.height + 3, args.width + 5, 3), dtype=torch.uint8, device=args.device)
            other_mask = traced(other)
            if other_mask.shape != other.shape[:2] or other_mask.dtype != torch.uint8:
                raise RuntimeError("El grafo exportado no conserva el tamaño de la imagen")
        finally:
            MultiScaleDeformableAttnFunction.apply = original

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        stage = Path(directory) / "model.ts"
        torch.jit.save(traced, str(stage), _extra_files={
            "contract": "terrain-semantic-rgb-v1", "trace_device": args.device,
            "checkpoint_sha256": SHA256, "classes.tsv": palette
        })
        with torch.no_grad():
            restored = torch.jit.load(str(stage), map_location=args.device).eval()
            torch.testing.assert_close(restored(rgb), actual)
        stage.rename(args.output)
    print(f"Mask2Former Swin-S · {count} clases · coincidencia al exportar {match:.3%} · {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--ontology", type=Path, help="JSON PerceptionMetrics con idx y rgb por clase")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--width", type=int, default=1024)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("La salida ya existe")
    if any(dim < 32 or dim % 32 for dim in (args.width, args.height)):
        parser.error("La resolución de red debe ser múltiplo positivo de 32")
    args.download = args.checkpoint is None
    args.checkpoint = args.checkpoint or PROJECT / "runtime/mask2former_swin_s_official.pt"
    try:
        export(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Error al exportar Mask2Former: {error}\n")


if __name__ == "__main__":
    main()
