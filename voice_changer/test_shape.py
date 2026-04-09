import torch
import numpy as np
from rvc_engine import RVCDecoder

ckpt = {
    "version": "v1",
    "config": [
        256, 1024, 768, 192, 256, 2, 6, 3, 0, "1", [3, 7, 11], [1, 3, 5], [10, 10, 2, 2], 512, [16, 16, 4, 4], 109, 0, 44100
    ],
    "weight": {"dummy": torch.zeros(1)}
}
decoder = RVCDecoder(ckpt, "cpu")
features = torch.randn(1, 9, 256)
f0 = torch.randn(1, 9)
f0_coarse = torch.randint(1, 256, (1, 9))
try:
    decoder(features, f0, f0_coarse)
except Exception as e:
    import traceback
    traceback.print_exc()
