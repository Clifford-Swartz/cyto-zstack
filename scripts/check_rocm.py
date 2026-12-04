import importlib.util
import torch
mods = ["numpy", "scipy", "PIL", "sklearn", "torchvision", "timm", "einops"]
print("Packages:", {m: importlib.util.find_spec(m) is not None for m in mods})
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
y = x @ x
torch.cuda.synchronize()
print("BF16 matmul on RX 7900 XTX OK:", y.shape)
