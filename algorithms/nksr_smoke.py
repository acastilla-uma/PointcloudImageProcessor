"""Exercise official NKSR inference on a small analytic sphere."""
import json
import time
import argparse

import numpy as np
import torch
import nksr

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--points', type=int, default=3000)
    args = parser.parse_args()
    torch.manual_seed(42)
    normals = torch.randn((args.points, 3), device='cuda')
    normals /= torch.linalg.vector_norm(normals, dim=1, keepdim=True)
    xyz = normals.clone()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    reconstructor = nksr.Reconstructor(torch.device('cuda:0'))
    field = reconstructor.reconstruct(xyz, normals, voxel_size=0.15, fused_mode=True)
    mesh = field.extract_dual_mesh(mise_iter=1)
    torch.cuda.synchronize()
    result = {'torch': torch.__version__, 'nksr': nksr.__version__, 'input_points': args.points,
              'device': torch.cuda.get_device_name(), 'vertices': len(mesh.v),
              'faces': len(mesh.f), 'seconds_including_model_load': time.perf_counter()-start,
              'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated()}
    if args.points >= 3000:
        assert len(mesh.v) > 0 and len(mesh.f) > 0
    assert np.isfinite(mesh.v.cpu().numpy()).all()
    print(json.dumps(result, indent=2))
