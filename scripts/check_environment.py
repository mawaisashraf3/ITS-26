"""Print hardware facts without assuming a CUDA device or VRAM size."""
import json
from pathlib import Path
import platform
import shutil
import subprocess

import psutil
import torch
import ultralytics


def inventory():
    memory = psutil.virtual_memory()
    free = shutil.disk_usage(Path.cwd()).free
    devices = [{"name": info.name, "vram_bytes": info.total_memory,
                "compute_capability": [info.major, info.minor]}
               for info in (torch.cuda.get_device_properties(index) for index in range(torch.cuda.device_count()))]
    driver = None
    if executable := shutil.which("nvidia-smi"):
        output = subprocess.run([executable, "--query-gpu=name,driver_version,memory.total",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                timeout=15, check=False)
        if output.returncode == 0:
            driver = output.stdout.strip().splitlines()
    return {"platform": platform.platform(), "python": platform.python_version(), "pytorch": torch.__version__,
            "ultralytics": ultralytics.__version__, "cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(), "cuda_devices": devices, "nvidia_smi": driver,
            "total_ram_bytes": memory.total, "available_ram_bytes": memory.available,
            "workspace_volume_free_bytes": free}


if __name__ == "__main__":
    print(json.dumps(inventory(), indent=2))
