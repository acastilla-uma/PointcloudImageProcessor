"""Fetch NVIDIA's CUDA compiler into this project; no system installation."""
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parent
BASE = 'https://developer.download.nvidia.com/compute/cuda/redist/'

if __name__ == '__main__':
    manifest = json.load(urllib.request.urlopen(BASE + 'redistrib_12.8.0.json'))
    destination = ROOT / 'cuda-12.8'
    destination.mkdir(exist_ok=True)
    for name in ('cuda_nvcc', 'cuda_cudart', 'cuda_cccl'):
        item = manifest[name]['linux-x86_64']
        archive = ROOT / Path(item['relative_path']).name
        if not archive.exists():
            print('Downloading', name, flush=True)
            urllib.request.urlretrieve(BASE + item['relative_path'], archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != item['sha256']:
            raise RuntimeError('SHA256 mismatch: ' + str(archive))
        with tarfile.open(archive) as source:
            for member in source.getmembers():
                # Official archive has one top-level directory; merge components.
                parts = Path(member.name).parts[1:]
                if not parts:
                    continue
                member.name = str(Path(*parts))
                source.extract(member, destination, filter='data')
        print('Ready', name, flush=True)
