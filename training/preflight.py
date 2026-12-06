"""Probe actual single-device memory with a forward/backward/update step."""
import argparse
import json

import torch

from models.network import CONFIGS, VARIANTS, RoadModel


def probe(variant, device, sizes, batches, precision):
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("A CUDA device is required for a measured CUDA memory probe.")
    if precision == "bf16":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError("The selected GPU does not support native BF16.")
    records = []
    for size in sizes:
        for batch in batches:
            record = {"image_size": size, "batch": batch, "precision": precision}
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                record.update(step(variant, device, size, batch, precision))
                record["status"] = "completed"
            except torch.cuda.OutOfMemoryError:
                record["status"] = "out-of-memory"
            records.append(record)
    gpu = torch.cuda.get_device_properties(device)
    return {"gpu": gpu.name, "total_vram_bytes": gpu.total_memory, "variant": variant, "tests": records,
            "scope": "Synthetic detection-feature loss with SGD momentum, without loader or target-assignment overhead"}


def step(variant, device, size, batch, precision):
    model = RoadModel(str(CONFIGS / f"{variant}.yaml"), verbose=False).to(device).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.937)
    images = torch.zeros((batch, 3, size, size), device=device)
    with torch.autocast(device_type="cuda", enabled=precision != "fp32",
                        dtype=torch.bfloat16 if precision == "bf16" else torch.float16):
        outputs = model(images)
        loss = sum(feature.float().square().mean() for feature in outputs)
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize(device)
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="baseline")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sizes", nargs="+", type=int, default=[640, 960, 1024])
    parser.add_argument("--batches", nargs="+", type=int, default=[8, 16])
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp16")
    args = parser.parse_args()
    if any(size < 64 or size % 32 for size in args.sizes) or any(batch < 2 for batch in args.batches):
        parser.error("Sizes must be multiples of 32 and batches must contain at least two samples.")
    print(json.dumps(probe(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
