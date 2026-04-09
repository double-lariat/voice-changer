import torch
import torch.nn.functional as F
f0 = torch.ones(1, 9)
sr = 44100
a = torch.arange(1, 513)
try:
    rad = f0 / sr * a
    print("without unsqueeze:", rad.shape)
except Exception as e:
    print("without unsqueeze failed:", e)

f0 = torch.ones(1, 9, 1)
try:
    rad = f0 / sr * a
    print("with unsqueeze:", rad.shape)
except Exception as e:
    print("with unsqueeze failed:", e)
