"""Ultralytics adapter and bounded checkpoint cache."""
from functools import lru_cache
import hashlib
from threading import RLock

from data.schema import CLASSES
from inspection.domain import Detection

_DEVICE_LOCK = RLock()


@lru_cache(maxsize=3)
def _load(path, digest, device):
    from ultralytics import YOLO

    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ValueError("Checkpoint changed during selection. Select it again.")
    model = YOLO(str(path), task="detect")
    if [model.names.get(index) for index in range(len(CLASSES))] != list(CLASSES) or len(model.names) != len(CLASSES):
        raise ValueError("Checkpoint classes do not match the ITS-26 taxonomy.")
    return model


def detect(checkpoint, frame, options):
    with _DEVICE_LOCK:
        model = _load(checkpoint.path, checkpoint.sha256, options.device)
        result = model.predict(frame, imgsz=options.image_size, conf=options.confidence,
                               iou=options.iou, device=options.device, verbose=False)[0]
        boxes = result.boxes
        if boxes is None:
            return ()
        coordinates = boxes.xyxyn.clamp(0, 1).cpu().tolist()
        classes = boxes.cls.int().cpu().tolist()
        scores = boxes.conf.cpu().tolist()
    return tuple(Detection(CLASSES[category], score, tuple(box))
                 for category, score, box in zip(classes, scores, coordinates)
                 if box[0] < box[2] and box[1] < box[3])
