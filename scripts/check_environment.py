"""Print the interpreter and accelerator used for experiments."""
import platform
import sys
import torch
import ultralytics


if __name__ == "__main__":
    print(f"Python {sys.version.split()[0]} | {platform.platform()}")
    print(f"PyTorch {torch.__version__} | Ultralytics {ultralytics.__version__}")
    print(f"CUDA build {torch.version.cuda} | available {torch.cuda.is_available()}")
    for index in range(torch.cuda.device_count()):
        print(f"CUDA {index}: {torch.cuda.get_device_name(index)}")
