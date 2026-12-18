"""Read the module tree of the verified OpenMMLab checkpoint for CPU inference.

The caller validates the SHA-256 before deserialization. Training-only objects
are placeholders. The inference script implements their evaluation operations.
"""
import pickle

from torch import nn


class Settings(dict):
    def __setstate__(self, state):
        """Training configuration is unused during inference."""


class Reader(pickle.Unpickler):
    replacements = {
        "ModuleList": nn.ModuleList,
        "Sequential": nn.Sequential,
        "Linear": nn.Linear,
        "Conv2d": nn.Conv2d,
        "ConfigDict": Settings,
        "Config": Settings,
    }

    def find_class(self, module, name):
        if module.split(".")[0] in {"mmcv", "mmseg", "mmengine", "mmdet"}:
            return self.replacements.get(name, nn.Module)
        return super().find_class(module, name)


class Loader:
    Unpickler = Reader
