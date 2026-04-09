import numpy as np
from rvc_engine import RVCEngine
import glob
pths = glob.glob("*.pth")
if pths:
    engine = RVCEngine(pths[0])
    audio = np.zeros(8192, dtype=np.float32)
    audio[0] = 0.1 # To pass noise gate
    engine._infer(audio)
