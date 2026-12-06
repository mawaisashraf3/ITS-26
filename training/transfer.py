"""Load compatible tensors from a trusted, explicitly chosen YOLOv8 checkpoint."""
import hashlib
from pathlib import Path

from ultralytics.nn.tasks import attempt_load_one_weight


def initialize(model, path):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    source, _ = attempt_load_one_weight(str(path), device="cpu", fuse=False)
    source_state = source.state_dict()
    weights = {}
    source_head = len(source.model) - 1
    target_head = len(model.model) - 1
    source_strides = {int(v): index for index, v in enumerate(source.stride)}
    for key, destination in model.state_dict().items():
        _, index, suffix = key.split(".", 2)
        index = int(index)
        source_key = key
        if index == target_head:
            segments = suffix.split(".", 2)
            if len(segments) != 3 or segments[0] not in {"cv2", "cv3"}:
                continue
            tower, branch, field = segments
            stride = int(model.stride[int(branch)])
            if stride not in source_strides:
                continue
            source_key = f"model.{source_head}.{tower}.{source_strides[stride]}.{field}"
        elif index >= source_head:
            continue
        elif model.model[index].type == "Sequential":
            if not suffix.startswith("0."):
                continue
            source_key = f"model.{index}.{suffix[2:]}"
        weight = source_state.get(source_key)
        if weight is not None and weight.shape == destination.shape:
            weights[key] = weight.to(destination.dtype)
    if not weights:
        raise ValueError("No shape-compatible pretrained tensors were found.")
    model.load_state_dict(weights, strict=False)
    return {"file": path.name, "sha256": digest, "loaded_tensors": len(weights),
            "target_tensors": len(model.state_dict())}
