"""Preserve the successfully built upstream binary as a local wheel.

This packages existing build artifacts and upstream metadata; it never modifies
NKSR's source or compiled extension. The wheel targets CPython 3.12, Linux x86-64,
PyTorch 2.7/CUDA 12.8, and the sm_89 GPU architecture used for this experiment.
"""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if __name__ == '__main__':
    algorithms = Path(__file__).resolve().parent
    package = algorithms / 'NKSR/package'
    binary = package / 'build/lib.linux-x86_64-cpython-312/nksr'
    if not (binary / '_C.so').is_file():
        raise RuntimeError('The upstream extension has not been built.')
    with tempfile.TemporaryDirectory(prefix='nksr-pack-') as temporary:
        staging = Path(temporary)
        shutil.copytree(binary, staging / 'nksr')
        metadata = staging / 'nksr-1.0.3.dist-info'
        metadata.mkdir()
        shutil.copyfile(package / 'nksr.egg-info/PKG-INFO', metadata / 'METADATA')
        (metadata / 'WHEEL').write_text(
            'Wheel-Version: 1.0\nGenerator: wheel pack\nRoot-Is-Purelib: false\n'
            'Tag: cp312-cp312-linux_x86_64\n', encoding='ascii')
        (metadata / 'top_level.txt').write_text('nksr\n', encoding='ascii')
        subprocess.run([sys.executable, '-m', 'wheel', 'pack', str(staging),
                        '-d', str(algorithms / 'nksr_wheels')], check=True)
