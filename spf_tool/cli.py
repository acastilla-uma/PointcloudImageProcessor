"""SPF inference and cautious binary-mask reporting."""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_ids(path):
    im = Image.open(path)
    if im.mode not in ('L', 'P', 'I', 'I;16'):
        raise ValueError('La etiqueta debe ser PNG de IDs de un solo canal, no una imagen RGB.')
    return np.asarray(im)


def metrics(pred, target):
    valid = target != 255
    if not valid.any():
        raise ValueError('No quedan píxeles evaluables después del mapeo.')
    cm = np.bincount(2 * target[valid].astype(int) + pred[valid].astype(int), minlength=4).reshape(2, 2)
    iou = []
    for i in range(2):
        union = cm[i, :].sum() + cm[:, i].sum() - cm[i, i]
        iou.append(float(cm[i, i] / union) if union else None)
    return cm, iou, int(valid.sum())


class InferenceSession:
    """Load SPF once and process aligned RGB/depth frames sequentially."""

    def __init__(self, args):
        import torch
        from ruamel.yaml import YAML
        repo = str(Path(args.repo).resolve())
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from semantic_front_end_filter.models import UnetAdaptiveBins
        checkpoint = Path(args.checkpoint).resolve()
        config = checkpoint.parent / 'ModelConfig.yaml'
        if not config.is_file():
            raise ValueError('Falta ModelConfig.yaml junto al checkpoint.')
        cfg = YAML(typ='safe').load(config.read_text(encoding='utf8'))
        if cfg.get('input_channel') != 4 or not cfg.get('output_mask'):
            raise ValueError('Se esperaba el modelo oficial de cuatro canales con salida de máscara.')
        device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else ('cpu' if args.device == 'auto' else args.device))
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA no está disponible en esta instalación de PyTorch.')
        train_config = checkpoint.parent / 'TrainConfig.yaml'
        if not train_config.is_file():
            raise ValueError('Falta TrainConfig.yaml junto al checkpoint.')
        train_cfg = YAML(typ='safe').load(train_config.read_text(encoding='utf8'))
        residual = train_cfg.get('sprase_traj_mask')
        if type(residual) is not bool:
            raise ValueError('TrainConfig.yaml debe indicar sprase_traj_mask como booleano.')
        model = UnetAdaptiveBins.build(**cfg)
        # Cargar únicamente archivos de confianza; los checkpoints antiguos pueden incluir objetos Python.
        try:
            ckpt = torch.load(str(checkpoint), map_location='cpu', weights_only=True)
        except TypeError:
            ckpt = torch.load(str(checkpoint), map_location='cpu')
        state = ckpt['model'] if 'model' in ckpt else ckpt
        state = {(k[7:] if k.startswith('module.') else k): v for k, v in state.items()}
        # El cargador oficial admite estos parámetros heredados que el forward actual no usa.
        legacy_keys = {'conv_out.0.weight', 'conv_out.0.bias'}
        unexpected = set(state) - set(model.state_dict())
        if unexpected - legacy_keys:
            raise ValueError('Parámetros inesperados en el checkpoint: ' + ', '.join(sorted(unexpected - legacy_keys)))
        for key in unexpected:
            del state[key]
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        self.model = model
        self.device = device
        self.config = cfg
        self.residual = residual
        self.depth_path = args.depth
        self.rgb_only_experimental = args.rgb_only_experimental
        digest = hashlib.sha256()
        with checkpoint.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        self.checkpoint_sha256 = digest.hexdigest()

    def predict(self, rgb, depth_input=None):
        import torch
        import torch.nn.functional as F
        device = self.device
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("RGB debe ser una imagen H×W×3.")
        h, w = rgb.shape[:2]
        if depth_input is not None or self.depth_path:
            depth = np.asarray(depth_input if depth_input is not None else np.load(self.depth_path, allow_pickle=False), dtype=np.float32)
            if depth.shape != (h, w) or not np.isfinite(depth).all() or (depth < 0).any():
                raise ValueError('La profundidad .npy debe ser H×W, finita, no negativa y alineada con RGB.')
        elif self.rgb_only_experimental:
            depth = np.zeros((h, w), np.float32)
        else:
            raise ValueError('Se requiere --depth o la opción explícita --rgb-only-experimental.')
        # El cargador original no redimensiona: evita alterar distancias dispersas sin un reproyectado.
        if (h, w) != (self.config['input_height'], self.config['input_width']):
            raise ValueError('Dimensiones requeridas por la configuración: {}×{} (alto×ancho); preparar RGB y profundidad conjuntamente.'.format(self.config['input_height'], self.config['input_width']))
        x = np.concatenate((rgb.astype(np.float32) / 255, depth[..., None]), axis=2)
        x = (x - np.array([.387, .394, .404, .120], np.float32)) / np.array([.322, .32, .30, 1.17], np.float32)
        tensor = torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
        if device.type == 'cuda': torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.inference_mode():
            out = self.model(tensor)
            out = F.interpolate(out, size=(h, w), mode='nearest')
            if out.shape[1] != 3:
                raise ValueError('Se esperaba una salida con dos canales de máscara y uno de distancia.')
            pred = out[:, :2].argmax(1)[0].cpu().numpy().astype(np.uint8)
            estimated_depth = out[0, 2].cpu().numpy()
            if self.residual:
                estimated_depth = estimated_depth + depth
            filtered_depth = np.where(pred == 1, estimated_depth, depth).astype(np.float32)
        if device.type == 'cuda': torch.cuda.synchronize()
        return pred, estimated_depth, filtered_depth, {'device': str(device), 'seconds': time.perf_counter()-t, 'torch': torch.__version__, 'checkpoint_sha256': self.checkpoint_sha256, 'input': 'RGB + profundidad proyectada' if depth_input is not None or self.depth_path else 'RGB + profundidad cero: experimental'}


def infer(args, rgb, depth_input=None):
    """Compatibility entry point for one-shot inference."""
    return InferenceSession(args).predict(rgb, depth_input=depth_input)


def main():
    p = argparse.ArgumentParser(description='Inferencia SPF y evaluación binaria explícita.')
    p.add_argument('--image', required=True); p.add_argument('--output', required=True)
    p.add_argument('--repo', default='upstream'); p.add_argument('--checkpoint')
    p.add_argument('--depth', help='Numpy H×W: distancia proyectada en metros, 0 = sin punto')
    p.add_argument('--rgb-only-experimental', action='store_true')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--prediction', help='Máscara binaria existente para ensayar informes sin inferencia')
    p.add_argument('--label', help='PNG de IDs, un canal')
    p.add_argument('--mapping', help='JSON: {"0": [IDs clase 0], "1": [IDs clase 1]}; otros ignorados')
    args = p.parse_args()
    try:
        rgb = np.asarray(Image.open(args.image).convert('RGB'))
        if args.prediction:
            pred = load_ids(args.prediction)
            info = {'input': 'predicción externa; no se ejecutó el modelo'}
        else:
            if not args.checkpoint: raise ValueError('Indica --checkpoint o --prediction.')
            pred, estimated_depth, filtered_depth, info = infer(args, rgb)
        if pred.shape != rgb.shape[:2] or not np.isin(pred, [0, 1]).all():
            raise ValueError('La predicción debe tener el tamaño de imagen y contener solo IDs 0 y 1.')
        output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pred.astype(np.uint8)).save(output / 'prediccion_ids.png')
        if not args.prediction:
            np.save(output / 'distancia_estimada.npy', estimated_depth, allow_pickle=False)
            np.save(output / 'distancia_filtrada.npy', filtered_depth, allow_pickle=False)
            fig, ax = plt.subplots()
            visible = np.ma.masked_where(~np.isfinite(filtered_depth) | (filtered_depth <= 0), filtered_depth)
            im = ax.imshow(visible, cmap='turbo', vmin=0, vmax=15)
            fig.colorbar(im, ax=ax, label='Distancia (m; escala hasta 15 m)')
            ax.set_title('Distancia filtrada por SPF')
            ax.axis('off')
            fig.tight_layout()
            fig.savefig(output / 'distancia_filtrada.png')
            plt.close(fig)
        colors = np.array([[240, 145, 40], [30, 150, 210]], dtype=np.uint8)
        overlay = (rgb.astype(float)*.55 + colors[pred]*.45).astype(np.uint8)
        Image.fromarray(overlay).save(output / 'superposicion.png')
        fig, ax = plt.subplots(); counts = np.bincount(pred.ravel(), minlength=2)
        ax.bar(['0', '1'], counts / counts.sum() * 100, color=['#ef9128', '#1e96d2']); ax.set_ylabel('% de píxeles'); ax.set_title('Distribución de predicción'); fig.tight_layout(); fig.savefig(output/'distribucion.png'); plt.close(fig)
        report = {'image': str(Path(args.image).resolve()), 'image_size_wh': [rgb.shape[1],rgb.shape[0]], 'prediction_counts': counts.tolist(), 'execution': info, 'python': platform.python_version(), 'warning': 'Clases SPF binarias; no equivalen directamente a clases semánticas RELLIS-3D.'}
        if args.label:
            if not args.mapping: raise ValueError('Para evaluar aporta --mapping explícito; no existe equivalencia automática válida.')
            label = load_ids(args.label)
            if label.shape != pred.shape: raise ValueError('Etiqueta e imagen deben tener el mismo tamaño.')
            mapping = json.loads(Path(args.mapping).read_text(encoding='utf8'))
            if set(mapping) != {'0', '1'} or not all(isinstance(mapping[k], list) for k in mapping): raise ValueError('El mapeo debe contener listas 0 y 1.')
            a, b = mapping['0'], mapping['1']
            if not a or not b or any(type(x) is not int or x < 0 for x in a+b) or set(a) & set(b): raise ValueError('Las listas de IDs deben ser no vacías, enteras, no negativas y disjuntas.')
            target = np.full(label.shape, 255, np.uint8); target[np.isin(label, a)] = 0; target[np.isin(label, b)] = 1
            cm, iou, n = metrics(pred, target)
            report['evaluation'] = {'mapping': mapping, 'label': str(Path(args.label).resolve()), 'valid_pixels': n, 'ignored_pixels': int(target.size-n), 'confusion_rows_truth_columns_prediction': cm.tolist(), 'iou': iou, 'mean_iou_present': float(np.mean([x for x in iou if x is not None]))}
            fig, ax = plt.subplots(); im = ax.imshow(cm, cmap='Blues'); fig.colorbar(im, ax=ax); ax.set(xticks=[0,1], yticks=[0,1], xlabel='Predicción', ylabel='Etiqueta', title='Matriz de confusión')
            for y in range(2):
                for x in range(2): ax.text(x,y,str(cm[y,x]),ha='center',va='center',color='white' if cm[y,x] > cm.max()/2 else 'black')
            fig.tight_layout(); fig.savefig(output/'matriz_confusion.png'); plt.close(fig)
        elif args.mapping: raise ValueError('--mapping requiere --label.')
        (output/'informe.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
        print('Informe:', output/'informe.json')
    except (ValueError, OSError, ImportError, RuntimeError, KeyError) as exc:
        p.exit(2, 'Error: {}\n'.format(exc))

if __name__ == '__main__': main()

