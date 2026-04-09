import torch
import torch.nn.functional as F

def test_device(device):
    f0 = torch.ones(1, 9, 1, device=device)
    upp = 512
    a = torch.arange(1, upp+1, dtype=f0.dtype, device=device)
    rad = f0 / 44100 * a
    rad2 = torch.fmod(rad[:, :-1, -1:].float() + 0.5, 1.0) - 0.5
    rad_acc = rad2.cumsum(dim=1).fmod(1.0).to(f0)
    rad_padded = F.pad(rad_acc, (0, 0, 1, 0), mode='constant')
    try:
        rad += rad_padded
        print(f"Success on {device}")
    except Exception as e:
        print(f"Fail on {device}: {e}")

test_device("cpu")
if torch.backends.mps.is_available():
    test_device("mps")
