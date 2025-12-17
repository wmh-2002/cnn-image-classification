from src.utils import get_device
import torch

device = get_device(use_gpu=True) 
print(torch.cuda.is_available(), "torch.cuda.is_available()")
print(device, "device")